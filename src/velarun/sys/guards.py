"""Unified `ResourceWatchdog` guarding Host RAM, RSS growth, Disk space, and Session Deadline.

Shared by BOTH `velarun.scheduler.engine` and `velarun.pipeline.isolated_runner` so Host-RAM
pressure recycling (`rc=89`), RSS growth alerts, two-tier disk warn/abort, and session deadline
checks have a single, tested implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Sequence

DEADLINE_EXIT_CODE = 85
TAINTED_RECYCLE_EXIT_CODE = 88
RAM_PRESSURE_RECYCLE_EXIT_CODE = 89


@dataclass(frozen=True)
class WorkerRamSample:
    """Per-worker RSS snapshot passed to `ResourceWatchdog.check_ram()`."""

    name: str
    rss_gb: float = 0.0
    baseline_rss_gb: float | None = None
    eligible_for_recycle: bool = True


@dataclass
class RamCheckResult:
    """Outcome of a single `ResourceWatchdog.check_ram()` evaluation."""

    avail_ram_gb: float | None = None
    warn_jobs: list[str] = field(default_factory=list)
    growth_alerts: list[tuple[str, str]] = field(default_factory=list)
    warn_alerts: list[tuple[str, str]] = field(default_factory=list)
    recycle_victim: str | None = None
    recycle_alert: str = ""


@dataclass
class DiskCheckResult:
    """Outcome of a single `ResourceWatchdog.check_disk()` evaluation."""

    avail_disk_gb: float
    warn_triggered: bool = False
    abort_triggered: bool = False
    message: str = ""


class ResourceWatchdog:
    """Stateful Host-RAM, RSS-growth, two-tier Disk, and Session-Deadline guard."""

    def __init__(
        self,
        *,
        ram_warn_gb: float = 5.0,
        ram_recycle_gb: float = 2.5,
        ram_growth_alert_gb: float = 12.0,
        ram_growth_streak_needed: int = 3,
        ram_growth_step_gb: float = 0.5,
        ram_growth_min_interval_s: float = 10.0,
        ram_streak_needed: int = 2,
        ram_min_interval_s: float = 0.25,
        disk_warn_gb: float = 4.0,
        disk_abort_gb: float = 1.5,
        label: str = "vr-par",
    ) -> None:
        self.ram_warn_gb = max(0.0, float(ram_warn_gb))
        self.ram_recycle_gb = max(0.0, float(ram_recycle_gb))
        self.ram_growth_alert_gb = max(0.0, float(ram_growth_alert_gb))
        self.ram_growth_streak_needed = max(1, int(ram_growth_streak_needed))
        self.ram_growth_step_gb = max(0.0, float(ram_growth_step_gb))
        self.ram_growth_min_interval_s = max(0.0, float(ram_growth_min_interval_s))
        self.ram_streak_needed = max(1, int(ram_streak_needed))
        self.ram_min_interval_s = max(0.0, float(ram_min_interval_s))
        self.disk_warn_gb = max(0.0, float(disk_warn_gb))
        self.disk_abort_gb = max(0.0, float(disk_abort_gb))
        self.label = str(label or "vr-par")

        self._ram_warned_jobs: set[str] = set()
        self._ram_growth_alerted_jobs: set[str] = set()
        # Per-worker monotonic growth tracker: name -> (peak_rss_gb, last_step_ts, climb_steps)
        self._ram_growth_state: dict[str, tuple[float, float, int]] = {}
        self._low_ram_streak: int = 0
        self._last_low_ram_ts: float = 0.0
        self._disk_warned: bool = False

    def clear_worker(self, name: str) -> None:
        """Clear per-worker alert latches when a worker exits."""
        self._ram_warned_jobs.discard(name)
        self._ram_growth_alerted_jobs.discard(name)
        self._ram_growth_state.pop(name, None)

    def reset_ram_streak(self) -> None:
        self._low_ram_streak = 0

    def deadline_reached(self) -> bool:
        """Return True if the active session deadline reserve has been hit."""
        from velarun.scheduler.budget import should_stop_for_deadline

        return bool(should_stop_for_deadline())

    def check_disk(self, avail_disk_gb: float) -> DiskCheckResult:
        """Evaluate two-tier disk guard (warn once below `disk_warn_gb`, abort below `disk_abort_gb`)."""
        avail = float(avail_disk_gb)
        res = DiskCheckResult(avail_disk_gb=avail)
        if (not self._disk_warned) and self.disk_warn_gb > self.disk_abort_gb and avail < self.disk_warn_gb:
            self._disk_warned = True
            res.warn_triggered = True
            res.message = (
                f"[{self.label}][WARN] Disk free {avail:.2f} GiB < {self.disk_warn_gb:.2f} GiB warn threshold"
            )
        if avail < self.disk_abort_gb:
            res.abort_triggered = True
            res.message = (
                f"Disk free {avail:.2f} GiB < {self.disk_abort_gb:.2f} GiB abort threshold"
            )
        return res

    def check_ram(
        self,
        avail_ram_gb: float | None,
        *,
        workers: Sequence[WorkerRamSample] = (),
        now: float | None = None,
    ) -> RamCheckResult:
        """Check per-worker RSS growth and Host-RAM pressure, picking the highest-RSS victim on recycle."""
        res = RamCheckResult(avail_ram_gb=avail_ram_gb)
        if not workers:
            return res

        t_now = time.monotonic() if now is None else float(now)

        # 1. Per-worker monotonic RSS growth alerts (filters one-time cold-load / model-swap plateaus)
        if self.ram_growth_alert_gb > 0.0:
            pressure_floor = max(self.ram_warn_gb * 2.0, self.ram_recycle_gb * 2.0)
            under_ram_pressure = (
                avail_ram_gb is not None and pressure_floor > 0.0 and float(avail_ram_gb) < pressure_floor
            )
            for w in workers:
                if w.baseline_rss_gb is None or w.name in self._ram_growth_alerted_jobs:
                    continue
                rss = float(w.rss_gb)
                base = float(w.baseline_rss_gb)
                delta = rss - base
                prev = self._ram_growth_state.get(w.name)
                if prev is None:
                    init_steps = 1 if delta >= max(self.ram_growth_step_gb, 0.5) else 0
                    self._ram_growth_state[w.name] = (max(base, rss), t_now, init_steps)
                    steps = init_steps
                else:
                    peak_rss, last_ts, steps = prev
                    if rss >= (peak_rss + self.ram_growth_step_gb):
                        if steps == 0 or (t_now - last_ts) >= self.ram_growth_min_interval_s:
                            steps += 1
                            self._ram_growth_state[w.name] = (rss, t_now, steps)
                        else:
                            # Same multi-second load burst: raise watermark without inflating step count
                            self._ram_growth_state[w.name] = (rss, last_ts, steps)

                if delta >= self.ram_growth_alert_gb and (
                    under_ram_pressure or steps >= self.ram_growth_streak_needed
                ):
                    self._ram_growth_alerted_jobs.add(w.name)
                    msg = (
                        f"[ALERT][HOST_RAM_GROWTH] job={w.name} rss={rss:.2f}GiB "
                        f"(+{delta:.2f}GiB above baseline {base:.2f}GiB, monotonic_steps={steps})!"
                    )
                    res.growth_alerts.append((w.name, msg))

        if avail_ram_gb is None:
            return res
        avail = float(avail_ram_gb)

        # 2. Low Host-RAM warn tier
        if self.ram_warn_gb > 0.0 and avail < self.ram_warn_gb:
            for w in workers:
                if w.name not in self._ram_warned_jobs:
                    self._ram_warned_jobs.add(w.name)
                    rss_seg = f" child_rss={w.rss_gb:.2f}GiB" if w.rss_gb > 0.0 else ""
                    msg = (
                        f"[ALERT][HOST_RAM_LOW] job={w.name} avail_ram={avail:.2f}GiB "
                        f"< warn={self.ram_warn_gb:.1f}GiB (recycle_floor={self.ram_recycle_gb:.1f}GiB){rss_seg}!"
                    )
                    res.warn_jobs.append(w.name)
                    res.warn_alerts.append((w.name, msg))

        # 3. Critical Host-RAM recycle tier (consecutive streak -> pick highest-RSS eligible victim)
        if self.ram_recycle_gb > 0.0 and avail < self.ram_recycle_gb:
            if self._low_ram_streak == 0 or (t_now - self._last_low_ram_ts) >= self.ram_min_interval_s:
                self._low_ram_streak += 1
                self._last_low_ram_ts = t_now
            if self._low_ram_streak >= self.ram_streak_needed:
                elig = [w for w in workers if w.eligible_for_recycle]
                if elig:
                    victim = max(elig, key=lambda x: float(x.rss_gb))
                    self._low_ram_streak = 0
                    rss_seg = f" (rss={victim.rss_gb:.2f}GiB)" if victim.rss_gb > 0.0 else ""
                    res.recycle_victim = victim.name
                    res.recycle_alert = (
                        f"[ALERT][HOST_RAM_RECYCLE] avail_ram={avail:.2f}GiB "
                        f"< {self.ram_recycle_gb:.1f}GiB — recycling {victim.name}{rss_seg} cleanly "
                        f"to prevent VM OOM-kill (rc={RAM_PRESSURE_RECYCLE_EXIT_CODE})!"
                    )
        else:
            self._low_ram_streak = 0

        return res


__all__ = [
    "DEADLINE_EXIT_CODE",
    "DiskCheckResult",
    "RAM_PRESSURE_RECYCLE_EXIT_CODE",
    "RamCheckResult",
    "ResourceWatchdog",
    "TAINTED_RECYCLE_EXIT_CODE",
    "WorkerRamSample",
]
