"""Runtime session deadline budgeting, `[step-hb]` parsing, and ETA overrun guards.

When running on time-limited cloud GPUs (Colab / RunPod / Vast.ai) or bounded budget windows,
setting `VR_SESSION_DEADLINE_TS` (Unix epoch seconds) lets the scheduler and child jobs
drain gracefully before hard wall-clock termination (`DEADLINE_EXIT_CODE = 85`).
"""
from __future__ import annotations

import os
import re
import time

DEADLINE_EXIT_CODE = 85
DEFAULT_DEADLINE_RESERVE_S = 180.0

_STEP_HB_RE = re.compile(
    r"\[step-hb\]"
    r"(?:\s+phase=(?P<phase>\S+))?"
    r"(?:.*?\bdone=(?P<done>\d+)/(?P<total>\d+))?"
    r"(?:.*?\bspd=(?P<spd>[0-9.]+)s/item)?"
    r"(?:.*?\beta=(?P<eta>[0-9.]+)(?P<eta_unit>[smh]))?"
    r"(?:.*?\bbs=(?P<bs>\d+))?"
)


def session_deadline_ts() -> float | None:
    """Return absolute Unix timestamp of the hard session deadline, or None if unbounded."""
    raw = os.environ.get("VR_SESSION_DEADLINE_TS", "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def deadline_reserve_s(default: float = DEFAULT_DEADLINE_RESERVE_S) -> float:
    """Return safety reserve seconds before hard deadline reserved for finalize/sync/shutdown."""
    raw = os.environ.get("VR_DEADLINE_RESERVE_S", "").strip()
    if not raw:
        return float(default)
    try:
        return max(0.0, float(raw))
    except ValueError:
        return float(default)


def raw_remaining_session_s(now: float | None = None) -> float | None:
    """Return raw seconds remaining until hard deadline `dl - cur`, or None if unbounded."""
    dl = session_deadline_ts()
    if dl is None:
        return None
    cur = time.time() if now is None else float(now)
    return dl - cur


def remaining_session_s(now: float | None = None, *, reserve_s: float | None = None) -> float | None:
    """Return usable seconds remaining before `deadline - reserve`, or None if unbounded."""
    dl = session_deadline_ts()
    if dl is None:
        return None
    cur = time.time() if now is None else float(now)
    res = deadline_reserve_s() if reserve_s is None else float(reserve_s)
    return (dl - res) - cur


def should_stop_for_deadline(
    *,
    now: float | None = None,
    reserve_s: float | None = None,
    min_work_s: float = 0.0,
) -> bool:
    """Return True if remaining usable budget is <= `min_work_s`."""
    rem = remaining_session_s(now=now, reserve_s=reserve_s)
    if rem is None:
        return False
    return rem <= float(min_work_s)


def effective_job_timeout_s(
    timeout_s: float | None,
    *,
    now: float | None = None,
    reserve_s: float | None = None,
    min_timeout_s: float = 15.0,
) -> float | None:
    """Clamp per-job timeout to remaining usable session budget when a deadline is active."""
    rem = remaining_session_s(now=now, reserve_s=reserve_s)
    if rem is None:
        return float(timeout_s) if timeout_s is not None else None
    capped = max(float(min_timeout_s), float(rem))
    if timeout_s is None or float(timeout_s) <= 0:
        return capped
    return min(float(timeout_s), capped)


_ANSI_STRIP_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_STEP_HB_SUB_RE = re.compile(r"\bsub=(?P<sd>\d+)(?:/(?P<st>\d+))?(?P<sopen>\+)?(?:\s|$)")
_STEP_HB_SUB_UNIT_RE = re.compile(r"\bsub_u=(?P<su>[A-Za-z0-9_-]+)")
_STEP_HB_GEN_RE = re.compile(r"\bgen=(?P<gen>\d+)")
_STEP_HB_TPS_RE = re.compile(r"\btps=(?P<tps>[0-9.]+)")


def parse_step_hb(line: str) -> dict | None:
    """Parse a structured `[step-hb]` heartbeat line emitted by long-running workers."""
    if "[step-hb]" not in line:
        return None
    clean = _ANSI_STRIP_RE.sub("", line) if "\x1b[" in line else line
    m = _STEP_HB_RE.search(clean)
    if not m:
        return None
    out: dict = {"phase": m.group("phase") or ""}
    if m.group("done") is not None and m.group("total") is not None:
        out["done"] = int(m.group("done"))
        out["total"] = int(m.group("total"))
    if m.group("spd") is not None:
        out["spd_s"] = float(m.group("spd"))
    if m.group("eta") is not None:
        unit = (m.group("eta_unit") or "m").lower()
        mult = 1.0 if unit == "s" else (3600.0 if unit == "h" else 60.0)
        out["eta_s"] = float(m.group("eta")) * mult
    if m.group("bs") is not None:
        out["bs"] = int(m.group("bs"))
    m_sub = _STEP_HB_SUB_RE.search(clean)
    if m_sub:
        out["sub_done"] = int(m_sub.group("sd"))
        out["sub_total"] = int(m_sub.group("st")) if m_sub.group("st") is not None else 0
        out["sub_open"] = bool(m_sub.group("sopen")) or (m_sub.group("st") is None)
    m_su = _STEP_HB_SUB_UNIT_RE.search(clean)
    if m_su:
        out["sub_unit"] = m_su.group("su")
    m_gen = _STEP_HB_GEN_RE.search(clean)
    if m_gen:
        out["gen_tokens"] = int(m_gen.group("gen"))
    m_tps = _STEP_HB_TPS_RE.search(clean)
    if m_tps:
        out["tps"] = float(m_tps.group("tps"))
    return out


class EtaOverrunGuard:
    """Abort runaway jobs whose observed ETA persistently exceeds `timeout_s * ratio`.

    Prevents a degraded/misconfigured worker (e.g. accidentally running at 10x slower speed)
    from burning hours before hitting the hard job timeout. Requires `consecutive` consecutive
    overrun heartbeats after `min_done` completed items so startup jitter never triggers false kills.
    """

    def __init__(
        self,
        *,
        timeout_s: float | None = None,
        ratio: float | None = None,
        min_done: int = 3,
        min_elapsed_s: float | None = None,
        consecutive: int | None = None,
        budget_s: float | None = None,
        factor: float | None = None,
        warmup_s: float | None = None,
        min_hb: int | None = None,
    ) -> None:
        t_val = timeout_s if timeout_s is not None else (budget_s if budget_s is not None else 0.0)
        r_val = ratio if ratio is not None else (factor if factor is not None else 1.6)
        w_val = min_elapsed_s if min_elapsed_s is not None else (warmup_s if warmup_s is not None else 90.0)
        c_val = consecutive if consecutive is not None else (min_hb if min_hb is not None else 3)
        self.timeout_s = float(t_val)
        self.budget_s = self.timeout_s
        self.ratio = max(1.0, float(r_val))
        self.factor = self.ratio
        self.min_done = max(1, int(min_done))
        self.min_elapsed_s = max(0.0, float(w_val))
        self.consecutive = max(1, int(c_val))
        self._streak = 0
        self.last_eta_s: float | None = None
        self.triggered_reason: str | None = None

    def observe(self, hb: dict, *, elapsed_s: float) -> str | None:
        """Feed one parsed `[step-hb]` dict; returns abort reason string if tripped, else None."""
        if self.timeout_s <= 0:
            return None
        done = int(hb.get("done") or 0)
        total = int(hb.get("total") or 0)
        if done < self.min_done or elapsed_s < self.min_elapsed_s:
            self._streak = 0
            return None

        eta_s: float | None = None
        if "eta_s" in hb:
            eta_s = float(hb["eta_s"])
        elif "spd_s" in hb and total > done:
            eta_s = float(hb["spd_s"]) * float(total - done)
        if eta_s is None:
            return None

        self.last_eta_s = eta_s
        projected_total = float(elapsed_s) + eta_s
        limit_s = self.timeout_s * self.ratio
        if projected_total > limit_s:
            self._streak += 1
            if self._streak >= self.consecutive:
                self.triggered_reason = (
                    f"ETA overrun ({projected_total / 60.0:.1f}m > "
                    f"{limit_s / 60.0:.1f}m limit for {self._streak} consecutive heartbeats)"
                )
                return self.triggered_reason
        else:
            self._streak = 0
        return None
