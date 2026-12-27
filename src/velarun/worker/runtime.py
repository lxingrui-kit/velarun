"""Zero-dependency worker heartbeat, session deadline check, and artifact publishing helpers."""
from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Callable

from velarun.scheduler import budget as _budget

DEADLINE_EXIT_CODE = _budget.DEADLINE_EXIT_CODE

_ETA_ALERTED_PHASES: set[str] = set()


def reset_eta_alerts() -> None:
    """Clear per-phase ETA overrun alert dedup state (primarily for tests)."""
    _ETA_ALERTED_PHASES.clear()


def emit_eval_heartbeat(
    phase: str,
    done: int,
    total: int,
    t0: float,
    *,
    resumed: int = 0,
    bs: int | None = None,
    min_total: int = 8,
    sub_done: int | None = None,
    sub_total: int | None = None,
    sub_open: bool = False,
    sub_unit: str = "",
    gen_tokens: int | None = None,
    tokens_per_sec: float | None = None,
) -> None:
    """Emit a standardized `[step-hb]` line parsed by the scheduler & profiler."""
    from velarun.worker.batch_client import verify_scheduler_handshake

    verify_scheduler_handshake(require_eval_ctrl=False, context=f"emit_eval_heartbeat({phase})")
    if total < int(min_total):
        return
    dt = max(1e-3, time.time() - float(t0))
    worked = max(0, int(done) - max(0, int(resumed)))
    sub_d = max(0, int(sub_done)) if sub_done is not None else 0
    sub_t = max(0, int(sub_total)) if sub_total is not None else 0
    if worked <= 0:
        spd = 0.0
        if sub_d > 0 and sub_t > sub_d and not sub_open:
            eta_m = max(0.0, float(sub_t - sub_d) * (dt / float(sub_d)) / 60.0)
        else:
            eta_m = 0.0
    else:
        spd = dt / float(worked)
        eta_m = max(0.0, float(total - done) * spd / 60.0)
    bs_part = f" bs={int(bs)}" if (bs is not None and int(bs) > 0) else ""
    extra_parts: list[str] = []
    if tokens_per_sec is not None and float(tokens_per_sec) >= 1.0:
        extra_parts.append(f"tps={float(tokens_per_sec):.0f}")
    if gen_tokens is not None and int(gen_tokens) > 0 and sub_d <= 0 and worked <= 0:
        extra_parts.append(f"gen={int(gen_tokens)}")
    if sub_d > 0:
        u_clean = "".join(ch for ch in str(sub_unit or "").strip() if ch.isalnum() or ch in ("_", "-"))
        if u_clean and u_clean != "sub":
            extra_parts.append(f"sub_u={u_clean}")
        if sub_t > 0 and not sub_open:
            extra_parts.append(f"sub={sub_d}/{sub_t}")
        else:
            extra_parts.append(f"sub={sub_d}+")
    extra_s = (" " + " ".join(extra_parts)) if extra_parts else ""
    line = f"[step-hb] phase={phase} done={done}/{total} spd={spd:.2f}s/item eta={eta_m:.1f}m{bs_part}{extra_s}"
    try:
        from velarun.logging.term import format_step_heartbeat

        line = format_step_heartbeat(line)
    except Exception:
        pass
    print(line, flush=True)
    if worked >= 2 and phase not in _ETA_ALERTED_PHASES:
        try:
            eta_thresh = float(os.environ.get("VR_ALERT_ETA_MIN", "60.0"))
        except ValueError:
            eta_thresh = 60.0
        if eta_thresh > 0.0 and eta_m > eta_thresh:
            _ETA_ALERTED_PHASES.add(phase)
            rem = max(0, int(total) - int(done))
            alert_line = (
                f"[ALERT][ETA_OVERRUN] phase={phase} done={done}/{total} (rem={rem}) "
                f"spd={spd:.2f}s/item eta={eta_m:.1f}m > {eta_thresh:.0f}m! "
                f"Check dataset split size / --max-items or decode throughput."
            )
            print(alert_line, flush=True)


def check_session_deadline(
    *,
    phase: str = "",
    done: int | None = None,
    total: int | None = None,
    reserve_s: float | None = None,
) -> bool:
    """Return True (and print a diagnostic line) when the outer session soft deadline is reached."""
    if not _budget.should_stop_for_deadline(reserve_s=reserve_s):
        return False
    dl = _budget.session_deadline_ts()
    rem = (dl - time.time()) if dl is not None else None
    res = _budget.deadline_reserve_s() if reserve_s is None else float(reserve_s)
    prog = f" done={done}/{total}" if (done is not None and total is not None) else ""
    ph = f" phase={phase}" if phase else ""
    rem_s = f"{rem:.0f}s" if rem is not None else "?"
    print(
        f"[deadline] graceful checkpoint stop:{ph}{prog} remaining={rem_s} <= reserve={res:.0f}s "
        f"(exit={DEADLINE_EXIT_CODE})",
        flush=True,
    )
    return True


def publish_artifact(
    path: Path | str,
    *,
    root: Path | str | None = None,
    silent: bool | None = None,
    force: bool = False,
    publisher: Callable[..., bool] | None = None,
) -> bool:
    """Publish a checkpoint or result file to the background uploader (best-effort)."""
    try:
        if publisher is not None:
            return bool(publisher(path, root=root, silent=silent, force=force))
        from velarun.storage import uploader as _uploader

        fn = getattr(_uploader, "publish_file", None)
        if fn is None:
            return False
        return bool(fn(path, root=root, silent=silent, force=force))
    except Exception:
        return False
