"""Canonical v3 dataclass IPC schema and Scheduler handshake verification.

Single Source of Truth shared by `velarun.scheduler.batch_control` and `velarun.worker.batch_client`.
Canonical keys ONLY (zero v1/v2 legacy doubled keys):
  - Control (`CtrlCommand`): `seq`, `target_bs`, `allow_reprobe`, `allow_downshift`, `reason`,
    `job`, `scheduler_pid`, `token`, `ts`, `schema_ver`.
  - Status (`WorkerStatus`): `seq`, `active_bs`, `oom_bs`, `max_bs`, `initial_bs`, `oom_count`,
    `oom_phase`, `fixed_pool`, `step`, `phase`, `client_id`, `telemetry`, `ts`, `schema_ver`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hmac
import os
import time
from typing import Any

from velarun._primitives import atomic_write_json, read_json_safe
from velarun.sys.proc import pid_is_alive

IPC_SCHEMA_VERSION = 3

EVAL_BS_CTRL_ENV = "VR_EVAL_BS_CTRL"
EVAL_BS_ACK_ENV = "VR_EVAL_BS_ACK"
SCHED_PID_ENV = "VR_SCHED_PID"
SCHED_TOKEN_ENV = "VR_SCHED_TOKEN"
SCHED_HANDSHAKE_ENV = "VR_SCHED_HANDSHAKE"
WARM_EVAL_BS_ENV = "VR_WARM_EVAL_BS"


class VelarunBypassError(RuntimeError):
    """Raised immediately when code attempts to bypass VelaRun Scheduler / EvalBatchClient enforcement."""


def _as_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _as_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


@dataclass
class CtrlCommand:
    """Canonical v3 scheduler-to-worker batch control message."""

    seq: int
    target_bs: int
    allow_reprobe: bool = False
    allow_downshift: bool = True
    reason: str = ""
    job: str = ""
    scheduler_pid: int = 0
    token: str = ""
    ts: float = field(default_factory=time.time)
    schema_ver: int = IPC_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_ver": IPC_SCHEMA_VERSION,
            "job": str(self.job or ""),
            "seq": int(self.seq),
            "target_bs": int(self.target_bs),
            "allow_reprobe": bool(self.allow_reprobe),
            "allow_downshift": bool(self.allow_downshift),
            "reason": str(self.reason or ""),
            "scheduler_pid": int(self.scheduler_pid),
            "token": str(self.token or ""),
            "ts": float(self.ts),
        }

    @classmethod
    def from_dict(cls, doc: Any) -> "CtrlCommand | None":
        if not isinstance(doc, dict) or "target_bs" not in doc:
            return None
        return cls(
            seq=_as_int(doc.get("seq"), 0),
            target_bs=_as_int(doc.get("target_bs"), 0),
            allow_reprobe=bool(doc.get("allow_reprobe", False)),
            allow_downshift=bool(doc.get("allow_downshift", True)),
            reason=str(doc.get("reason") or ""),
            job=str(doc.get("job") or ""),
            scheduler_pid=_as_int(doc.get("scheduler_pid"), 0),
            token=str(doc.get("token") or ""),
            ts=_as_float(doc.get("ts"), 0.0),
            schema_ver=_as_int(doc.get("schema_ver"), IPC_SCHEMA_VERSION),
        )


@dataclass
class WorkerTelemetry:
    """Live worker execution, demand, progress, and allocator/DXGI telemetry."""

    live_bs: int = 0
    live_bs_reported: bool = False
    remaining_items: int = 0
    active_tokens: int = 0
    token_budget_pauses: int = 0
    watermark_pauses: int = 0
    tokens_per_sec: float = 0.0
    gen_tokens: int = 0
    decode_steps: int = 0
    sub_done: int = 0
    sub_total: int = 0
    sub_open: bool = False
    sub_unit: str = ""
    torch_reserved_gb: float = 0.0
    torch_allocated_gb: float = 0.0
    dxgi_nonlocal_gb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "live_bs": int(self.live_bs),
            "live_bs_reported": bool(self.live_bs_reported),
            "remaining_items": max(0, int(self.remaining_items)),
            "active_tokens": max(0, int(self.active_tokens)),
            "token_budget_pauses": max(0, int(self.token_budget_pauses)),
            "watermark_pauses": max(0, int(self.watermark_pauses)),
            "tokens_per_sec": round(max(0.0, float(self.tokens_per_sec)), 3),
            "gen_tokens": max(0, int(self.gen_tokens)),
            "decode_steps": max(0, int(self.decode_steps)),
            "sub_done": max(0, int(self.sub_done)),
            "sub_total": max(0, int(self.sub_total)),
            "sub_open": bool(self.sub_open),
            "sub_unit": str(self.sub_unit or ""),
            "torch_reserved_gb": round(max(0.0, float(self.torch_reserved_gb)), 3),
            "torch_allocated_gb": round(max(0.0, float(self.torch_allocated_gb)), 3),
            "dxgi_nonlocal_gb": round(max(0.0, float(self.dxgi_nonlocal_gb)), 4),
        }

    @classmethod
    def from_dict(cls, doc: Any) -> "WorkerTelemetry":
        if not isinstance(doc, dict):
            return cls()
        return cls(
            live_bs=max(0, _as_int(doc.get("live_bs"), 0)),
            live_bs_reported=bool(doc.get("live_bs_reported", False)),
            remaining_items=max(0, _as_int(doc.get("remaining_items"), 0)),
            active_tokens=max(0, _as_int(doc.get("active_tokens"), 0)),
            token_budget_pauses=max(0, _as_int(doc.get("token_budget_pauses"), 0)),
            watermark_pauses=max(0, _as_int(doc.get("watermark_pauses"), 0)),
            tokens_per_sec=max(0.0, _as_float(doc.get("tokens_per_sec"), 0.0)),
            gen_tokens=max(0, _as_int(doc.get("gen_tokens"), 0)),
            decode_steps=max(0, _as_int(doc.get("decode_steps"), 0)),
            sub_done=max(0, _as_int(doc.get("sub_done"), 0)),
            sub_total=max(0, _as_int(doc.get("sub_total"), 0)),
            sub_open=bool(doc.get("sub_open", False)),
            sub_unit=str(doc.get("sub_unit") or ""),
            torch_reserved_gb=max(0.0, _as_float(doc.get("torch_reserved_gb"), 0.0)),
            torch_allocated_gb=max(0.0, _as_float(doc.get("torch_allocated_gb"), 0.0)),
            dxgi_nonlocal_gb=max(0.0, _as_float(doc.get("dxgi_nonlocal_gb"), 0.0)),
        )


@dataclass
class WorkerStatus:
    """Canonical v3 worker-to-scheduler acknowledgement and telemetry status."""

    seq: int = 0
    active_bs: int = 0
    oom_bs: int | None = None
    max_bs: int = 0
    initial_bs: int = 0
    oom_count: int = 0
    oom_phase: str = ""
    fixed_pool: bool = False
    step: int = 0
    phase: str = ""
    client_id: str = ""
    telemetry: WorkerTelemetry = field(default_factory=WorkerTelemetry)
    ts: float = field(default_factory=time.time)
    schema_ver: int = IPC_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        oom_val = int(self.oom_bs) if (self.oom_bs is not None and int(self.oom_bs) > 0) else None
        return {
            "schema_ver": IPC_SCHEMA_VERSION,
            "client_id": str(self.client_id or ""),
            "seq": int(self.seq),
            "active_bs": int(self.active_bs),
            "initial_bs": int(self.initial_bs),
            "max_bs": int(self.max_bs),
            "oom_bs": oom_val,
            "oom_count": int(self.oom_count),
            "oom_phase": str(self.oom_phase or ""),
            "fixed_pool": bool(self.fixed_pool),
            "step": int(self.step),
            "phase": str(self.phase or ""),
            "telemetry": self.telemetry.to_dict(),
            "ts": round(float(self.ts), 2),
        }

    @classmethod
    def from_dict(cls, doc: Any) -> "WorkerStatus | None":
        if not isinstance(doc, dict) or "active_bs" not in doc:
            return None
        raw_oom = doc.get("oom_bs")
        oom_val = _as_int(raw_oom, 0) if raw_oom is not None else None
        if oom_val is not None and oom_val <= 0:
            oom_val = None
        return cls(
            seq=_as_int(doc.get("seq"), 0),
            active_bs=_as_int(doc.get("active_bs"), 0),
            oom_bs=oom_val,
            max_bs=_as_int(doc.get("max_bs"), 0),
            initial_bs=_as_int(doc.get("initial_bs"), 0),
            oom_count=_as_int(doc.get("oom_count"), 0),
            oom_phase=str(doc.get("oom_phase") or ""),
            fixed_pool=bool(doc.get("fixed_pool", False)),
            step=_as_int(doc.get("step"), 0),
            phase=str(doc.get("phase") or ""),
            client_id=str(doc.get("client_id") or ""),
            telemetry=WorkerTelemetry.from_dict(doc.get("telemetry")),
            ts=_as_float(doc.get("ts"), 0.0),
            schema_ver=_as_int(doc.get("schema_ver"), IPC_SCHEMA_VERSION),
        )


def write_ctrl_msg(path: str, cmd: CtrlCommand) -> None:
    """Atomically write a canonical v3 `CtrlCommand` JSON file."""
    atomic_write_json(path, cmd.to_dict(), indent=2)


def read_ctrl_msg(path: str) -> CtrlCommand | None:
    """Read and parse a canonical v3 `CtrlCommand` JSON file (or `None` if absent/corrupt)."""
    return CtrlCommand.from_dict(read_json_safe(path))


def write_ack_msg(path: str, status: WorkerStatus) -> None:
    """Atomically write a canonical v3 `WorkerStatus` JSON file."""
    atomic_write_json(path, status.to_dict(), indent=2)


def read_ack_msg(path: str) -> WorkerStatus | None:
    """Read and parse a canonical v3 `WorkerStatus` JSON file (or `None` if absent/corrupt)."""
    return WorkerStatus.from_dict(read_json_safe(path))


def is_active_cuda_process(device: Any = None) -> bool:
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


def _validate_handshake_file(path: str, env_pid: int, env_token: str) -> tuple[bool, str]:
    doc = read_json_safe(path)
    if not isinstance(doc, dict):
        return False, f"handshake file missing or unreadable ({path!r})"
    file_pid = _as_int(doc.get("scheduler_pid"), 0)
    file_tok = str(doc.get("token") or "")
    if file_pid <= 0 or not file_tok:
        return False, f"handshake file missing scheduler_pid/token ({path!r})"
    if file_pid != env_pid:
        return False, f"VR_SCHED_PID={env_pid} does not match handshake scheduler_pid={file_pid}"
    if file_pid == os.getpid():
        return False, "self-spoofed scheduler_pid == current process PID is FORBIDDEN"
    if not pid_is_alive(file_pid):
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
    """Enforce live parent `velarun.Scheduler` IPC handshake on active CUDA processes."""
    if not is_active_cuda_process(device):
        return

    env_pid = _as_int(os.environ.get(SCHED_PID_ENV, "").strip(), 0)
    env_tok = os.environ.get(SCHED_TOKEN_ENV, "").strip()
    eff_ctrl = (
        str(ctrl_path).strip()
        if ctrl_path is not None and str(ctrl_path).strip()
        else os.environ.get(EVAL_BS_CTRL_ENV, "").strip()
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


__all__ = [
    "CtrlCommand",
    "EVAL_BS_ACK_ENV",
    "EVAL_BS_CTRL_ENV",
    "IPC_SCHEMA_VERSION",
    "SCHED_HANDSHAKE_ENV",
    "SCHED_PID_ENV",
    "SCHED_TOKEN_ENV",
    "VelarunBypassError",
    "WARM_EVAL_BS_ENV",
    "WorkerStatus",
    "WorkerTelemetry",
    "is_active_cuda_process",
    "read_ack_msg",
    "read_ctrl_msg",
    "verify_scheduler_handshake",
    "write_ack_msg",
    "write_ctrl_msg",
]
