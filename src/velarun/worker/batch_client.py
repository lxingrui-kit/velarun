"""Worker-side dynamic eval batch client and TCP-CUBIC OOM backoff controller.

Speaks the unified JSON control/ack protocol with `velarun.scheduler.gpu.EvalBatchController`
via `VR_EVAL_BS_*` env vars (supporting both `target_bs` and `batch_size` JSON fields).
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
import re
import time
import traceback
from typing import Any

from velarun.worker.io import atomic_write_json

EVAL_BS_CTRL_ENV = "VR_EVAL_BS_CTRL"
EVAL_BS_ACK_ENV = "VR_EVAL_BS_ACK"
LEGACY_EVAL_BS_CTRL_ENVS = ("VR_EVAL_BS_CTRL_FILE",)
LEGACY_EVAL_BS_ACK_ENVS = ("VR_EVAL_BS_ACK_FILE",)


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


def _read_json_safe(path: str) -> dict[str, Any] | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError):
        return None


def _env_first(primary: str, fallbacks: tuple[str, ...]) -> str:
    val = os.environ.get(primary, "").strip()
    if val:
        return val
    for k in fallbacks:
        v = os.environ.get(k, "").strip()
        if v:
            return v
    return ""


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
        self.initial_batch_size = max(1, int(initial_batch_size or 1))
        self.batch_size = self.initial_batch_size
        self.min_batch_size = max(1, int(min_batch_size or 1))
        self.max_batch_size = max(0, int(max_batch_size or 0))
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

        self.oom_ceiling: int | None = None
        self.oom_count = 0
        self.last_oom_phase = ""
        self.last_phase = ""
        self.last_seq = 0
        self._last_legacy_bs: int | None = None
        self._safe_prev_bs: int | None = None
        self._consecutive_ooms = 0
        self._last_oom_step = -1
        self._acked_initial = False
        self._acked_step1 = False

    def _write_ack(self, step: int, *, phase: str = "") -> None:
        if not self.ack_path:
            return
        oom_val = int(self.oom_ceiling) if self.oom_ceiling is not None else None
        payload = {
            "batch_size": int(self.batch_size),
            "active_bs": int(self.batch_size),
            "initial_batch_size": int(self.initial_batch_size),
            "oom_ceiling": oom_val,
            "oom_bs": oom_val,
            "oom_count": int(self.oom_count),
            "oom_phase": str(self.last_oom_phase or ""),
            "seq": int(self.last_seq),
            "ack_seq": int(self.last_seq),
            "step": int(step),
            "phase": str(phase or ""),
            "ts": round(time.time(), 2),
        }
        try:
            atomic_write_json(self.ack_path, payload, indent=2)
        except OSError:
            pass

    def poll_batch(self, step: int, *, phase: str = "", cap: int = 0) -> int:
        """Read scheduler batch-size command at batch boundary and emit ack when state advances."""
        step_i = max(0, int(step))
        phase_s = str(phase or "")
        changed = False
        seq_adv = False
        phase_unlocked = False
        phase_changed = bool(phase_s and self.last_phase and phase_s != self.last_phase)
        if phase_s:
            self.last_phase = phase_s
        if self._consecutive_ooms > 0 and step_i > self._last_oom_step:
            self._consecutive_ooms = 0
        if phase_s and self.last_oom_phase and phase_s != self.last_oom_phase and self.oom_ceiling is not None:
            self.oom_ceiling = None
            self._consecutive_ooms = 0
            self._safe_prev_bs = None
            phase_unlocked = True

        if self.ctrl_path:
            doc = _read_json_safe(self.ctrl_path)
            if isinstance(doc, dict) and ("batch_size" in doc or "target_bs" in doc):
                raw_seq = doc.get("seq")
                seq = int(raw_seq or 0) if raw_seq is not None else None
                raw_val = doc.get("batch_size") if doc.get("batch_size") is not None else doc.get("target_bs")
                raw_bs = max(self.min_batch_size, int(raw_val or self.batch_size))
                is_new_cmd = (seq > self.last_seq) if seq is not None else (raw_bs != self._last_legacy_bs)
                if is_new_cmd:
                    seq_adv = True
                    target_bs = raw_bs
                    if self.max_batch_size > 0:
                        target_bs = min(target_bs, self.max_batch_size)
                    allow_reprobe = bool(doc.get("allow_reprobe"))
                    if allow_reprobe and self.oom_ceiling is not None and target_bs >= self.oom_ceiling:
                        self.oom_ceiling = None
                    if self.oom_ceiling is not None and target_bs >= self.oom_ceiling:
                        target_bs = self.batch_size
                    if target_bs > self.batch_size:
                        old_bs = self.batch_size
                        self._safe_prev_bs = old_bs
                        self.batch_size = target_bs
                        changed = True
                        ph_s = f" ({phase_s})" if phase_s else ""
                        reprobe_s = " reprobe" if allow_reprobe else ""
                        print(
                            f"{self.tag} [dyn-eval-bs] step={step_i}{ph_s}: B{old_bs} -> B{target_bs} "
                            f"(headroom upshift{reprobe_s})",
                            flush=True,
                        )
                    if seq is not None:
                        self.last_seq = seq
                    else:
                        self._last_legacy_bs = raw_bs

        need_step1_ack = step_i >= 1 and not self._acked_step1
        if self.ack_path and (
            changed
            or seq_adv
            or phase_unlocked
            or phase_changed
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

    def handle_batch_oom(
        self,
        step: int,
        *,
        exc: BaseException | None = None,
        torch_mod: Any = None,
        phase: str = "",
        active_batch_size: int | None = None,
    ) -> int | None:
        """Roll back batch size gently on CUDA OOM and report temporary OOM ceiling via ack.

        Returns the new fallback batch size, or `None` if `exc` is not CUDA OOM or `failed_bs`
        is already at `min_batch_size`.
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
            return None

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
        self.oom_ceiling = failed_bs if self.oom_ceiling is None else min(self.oom_ceiling, failed_bs)
        self.batch_size = fallback_bs
        gc.collect()
        if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        self._acked_initial = True
        self._write_ack(step_i, phase=phase)
        ph_s = f" ({phase})" if phase else ""
        print(
            f"{self.tag} [dyn-eval-bs] step={step_i}{ph_s}: B{failed_bs} CUDA OOM -> "
            f"rollback B{fallback_bs} (temp ceiling<{self.oom_ceiling})",
            flush=True,
        )
        return fallback_bs


# Convenience alias matching scheduler terminology
EvalBatchWorker = EvalBatchClient
