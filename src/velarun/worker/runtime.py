"""Zero-dependency worker heartbeat, session deadline check, and artifact publishing helpers."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Callable

from velarun.scheduler import budget as _budget

DEADLINE_EXIT_CODE = _budget.DEADLINE_EXIT_CODE


def emit_eval_heartbeat(
    phase: str,
    done: int,
    total: int,
    t0: float,
    *,
    resumed: int = 0,
    bs: int | None = None,
    min_total: int = 8,
) -> None:
    """Emit a standardized `[step-hb]` line parsed by the scheduler & profiler."""
    from velarun.worker.batch_client import verify_scheduler_handshake

    verify_scheduler_handshake(require_eval_ctrl=False, context=f"emit_eval_heartbeat({phase})")
    if total < int(min_total):
        return
    dt = max(1e-3, time.time() - float(t0))
    worked = max(0, int(done) - max(0, int(resumed)))
    if worked <= 0:
        spd = 0.0
        eta_m = 0.0
    else:
        spd = dt / float(worked)
        eta_m = max(0.0, float(total - done) * spd / 60.0)
    bs_part = f" bs={int(bs)}" if (bs is not None and int(bs) > 0) else ""
    line = f"[step-hb] phase={phase} done={done}/{total} spd={spd:.2f}s/item eta={eta_m:.1f}m{bs_part}"
    try:
        from velarun.logging.term import format_step_heartbeat

        line = format_step_heartbeat(line)
    except Exception:
        pass
    print(line, flush=True)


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
