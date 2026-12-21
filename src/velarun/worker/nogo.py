"""Dynamic mid-run & per-arm NO-GO gate registration and scheduler IPC.

Allows any evaluation/experiment arm to register live kill-gates (e.g., cumulative
percentage-point gain/drop on a benchmark vs. a baseline, mathematical impossibility
to reach target, Wilson upper-CI futility, declarative `Gate`/`Versus` clauses, or
custom predicates) and emit a first-class NO-GO signal (`NOGO_EXIT_CODE = 87`).

When triggered:
  - Worker atomically writes a structured JSON verdict to `VR_NOGO_SIGNAL`
    and prints `[NO-GO] scope=... job=... gate=... reason=... (exit=87)`.
  - `velarun.Scheduler` immediately detects the signal (via IPC file polling and/or
    exit code `87`), NEVER retries the job as a transient crash, persists
    `<log_dir>/nogo_verdict.json`, and according to `scope`:
      - `"run"`   (default): cancels all inflight sibling arms & skips all pending
                             jobs in the current run so the outer queue moves
                             immediately to the next task (`RunResult.rc == 87`).
      - `"group"`: cancels inflight & pending jobs in the same `Job.group` only,
                   freeing the GPU immediately for the next group/task inside the
                   same `Scheduler` manifest.
      - `"job"`:   stops only this arm cleanly (and skips its strict `after=`
                   dependents), letting unrelated arms continue.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import sys
import time
from typing import Any, Callable, Mapping

from velarun.pipeline.gates import Gate, evaluate_gates
from velarun.worker.io import atomic_write_json
from velarun.worker.stats import wilson_ci

NOGO_EXIT_CODE = 87
NOGO_SIGNAL_ENV = "VR_NOGO_SIGNAL"
NOGO_JOB_ENV = "VR_NOGO_JOB"
NOGO_SCOPE_ENV = "VR_NOGO_SCOPE"
NOGO_GROUP_ENV = "VR_NOGO_GROUP"
VALID_NOGO_SCOPES = ("run", "group", "job")


class NoGoTriggeredError(RuntimeError):
    """Raised by `ArmNoGoMonitor` when a registered dynamic NO-GO gate fires."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payload: dict[str, Any] = dict(payload)
        self.gate: str = str(self.payload.get("gate") or "nogo")
        self.reason: str = str(self.payload.get("reason") or "dynamic NO-GO triggered")
        self.scope: str = str(self.payload.get("scope") or "run")
        self.group: str = str(self.payload.get("group") or "")
        self.job: str = str(self.payload.get("job") or "")
        self.exit_code: int = NOGO_EXIT_CODE
        super().__init__(f"[NO-GO] scope={self.scope} job={self.job} gate={self.gate}: {self.reason}")


def _normalize_scope(scope: str | None) -> str:
    raw = str(scope or os.environ.get(NOGO_SCOPE_ENV) or "run").strip().lower()
    if raw not in VALID_NOGO_SCOPES:
        raise ValueError(f"Invalid NO-GO scope {scope!r}; expected one of {VALID_NOGO_SCOPES}")
    return raw


def nogo_signal_path(explicit: str | None = None) -> str:
    """Return active NO-GO IPC signal file path (`VR_NOGO_SIGNAL`), or empty string."""
    if explicit is not None:
        return str(explicit).strip()
    return os.environ.get(NOGO_SIGNAL_ENV, "").strip()


def read_nogo_signal(path: str | None = None) -> dict[str, Any] | None:
    """Safely read and parse the shared NO-GO IPC JSON file, returning None if absent/invalid."""
    sig_p = nogo_signal_path(path)
    if not sig_p or not os.path.isfile(sig_p):
        return None
    try:
        with open(sig_p, encoding="utf-8") as fh:
            doc = json.load(fh)
        if isinstance(doc, dict) and doc.get("triggered"):
            return doc
    except (OSError, ValueError):
        return None
    return None


def is_nogo_triggered(
    path: str | None = None,
    *,
    group: str | None = None,
) -> dict[str, Any] | None:
    """Return the active NO-GO payload if it applies to the current run or `group`, else None."""
    doc = read_nogo_signal(path)
    if doc is None:
        return None
    scope = str(doc.get("scope") or "run").lower()
    if scope == "run":
        return doc
    if scope == "group":
        my_group = str(group if group is not None else (os.environ.get(NOGO_GROUP_ENV) or "")).strip()
        sig_group = str(doc.get("group") or "").strip()
        if my_group and sig_group and my_group == sig_group:
            return doc
        # Support multi-group signal history stored under `group_signals`
        gs = doc.get("group_signals")
        if isinstance(gs, dict) and my_group and my_group in gs:
            entry = gs[my_group]
            if isinstance(entry, dict):
                return entry
    return None


def signal_nogo(
    reason: str,
    *,
    gate: str = "manual",
    scope: str | None = None,
    group: str | None = None,
    job: str | None = None,
    metrics: Mapping[str, Any] | None = None,
    signal_path: str | None = None,
    exit_process: bool = False,
) -> dict[str, Any]:
    """Emit a standardized dynamic NO-GO verdict to stdout + `VR_NOGO_SIGNAL` IPC file.

    When `exit_process=True`, exits immediately with `NOGO_EXIT_CODE` (`87`).
    """
    eff_scope = _normalize_scope(scope)
    eff_group = str(group if group is not None else (os.environ.get(NOGO_GROUP_ENV) or "")).strip()
    eff_job = str(job if job is not None else (os.environ.get(NOGO_JOB_ENV) or "")).strip()
    if eff_scope == "group" and not eff_group:
        # Without a group tag, fall back cleanly to run scope rather than silently no-oping
        eff_scope = "run"

    payload: dict[str, Any] = {
        "triggered": True,
        "scope": eff_scope,
        "group": eff_group,
        "job": eff_job,
        "gate": str(gate or "manual"),
        "reason": str(reason or "dynamic NO-GO triggered"),
        "metrics": dict(metrics or {}),
        "exit_code": NOGO_EXIT_CODE,
        "ts": time.time(),
    }

    sig_p = nogo_signal_path(signal_path)
    if sig_p:
        try:
            existing = read_nogo_signal(sig_p)
            to_write = dict(payload)
            if existing is not None:
                # Preserve existing group_signals map and never downgrade a run-level NO-GO
                prev_gs = dict(existing.get("group_signals") or {}) if isinstance(existing.get("group_signals"), dict) else {}
                if eff_scope == "group" and eff_group:
                    prev_gs[eff_group] = dict(payload)
                if str(existing.get("scope") or "").lower() == "run" and eff_scope != "run":
                    to_write = dict(existing)
                if prev_gs:
                    to_write["group_signals"] = prev_gs
            elif eff_scope == "group" and eff_group:
                to_write["group_signals"] = {eff_group: dict(payload)}
            atomic_write_json(sig_p, to_write, indent=2)
        except OSError:
            pass

    grp_part = f" group={eff_group}" if eff_group else ""
    job_part = f" job={eff_job}" if eff_job else ""
    print(
        f"[NO-GO] scope={eff_scope}{grp_part}{job_part} gate={payload['gate']} "
        f"reason={payload['reason']} (exit={NOGO_EXIT_CODE})",
        flush=True,
    )
    if exit_process:
        sys.exit(NOGO_EXIT_CODE)
    return payload


def _extract_dotted(doc: Any, dotted_key: str) -> float | None:
    cur = doc
    for part in str(dotted_key).split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    if cur is None:
        return None
    try:
        return float(cur)
    except (TypeError, ValueError):
        return None


def _z_for_alpha(alpha: float) -> float:
    """Two-sided normal quantile z_{1 - alpha/2} (standard common values + Acklam approx)."""
    a = float(alpha)
    if abs(a - 0.05) < 1e-9:
        return 1.959963984540054
    if abs(a - 0.01) < 1e-9:
        return 2.5758293035489004
    if abs(a - 0.10) < 1e-9:
        return 1.6448536269514722
    # Pure-stdlib Beasley-Springer-Moro approximation for general p = 1 - alpha/2
    p = max(1e-9, min(1.0 - 1e-9, 1.0 - a / 2.0))
    if p < 0.5:
        p = 1.0 - p
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    return t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)


@dataclass
class DeltaPpGate:
    """Online percentage-point gain/drop kill-gate for benchmark evaluations.

    Supports three complementary early-stop checks:
      1. **Cumulative pp threshold** (`done >= min_samples`):
         triggers NO-GO if `(cur - baseline) * scale < min_delta_pp`.
      2. **Mathematical impossibility bound** (`check_impossible=True`, when `k` and
         `total` are provided and `scale == 100.0`):
         triggers immediately (even before `min_samples` if `done >= 1`) whenever even
         scoring 100% on ALL remaining `total - done` items still yields
         `((k + total - done) / total - baseline) * 100 < min_delta_pp`!
      3. **Wilson upper-CI futility** (`wilson_alpha` set, e.g. `0.05`, when `k` is
         provided and `done >= min_samples`):
         triggers NO-GO when the Wilson upper confidence bound is strictly below
         `baseline + min_delta_pp / scale`, certifying statistical futility.
    """

    name: str
    metric: str
    baseline: float | None = None
    baseline_file: str | None = None
    baseline_key: str | None = None
    min_delta_pp: float = 0.0
    min_samples: int = 10
    scale: float = 100.0
    check_impossible: bool = True
    wilson_alpha: float | None = None
    _cached_baseline: float | None = field(default=None, init=False, repr=False)

    def resolve_baseline(self, metrics: Mapping[str, Any] | None = None) -> float | None:
        if self.baseline is not None:
            return float(self.baseline)
        if self._cached_baseline is not None:
            return self._cached_baseline
        if self.baseline_file and os.path.isfile(self.baseline_file):
            try:
                with open(self.baseline_file, encoding="utf-8") as fh:
                    doc = json.load(fh)
                key = self.baseline_key or self.metric
                val = _extract_dotted(doc, key)
                if val is not None:
                    self._cached_baseline = val
                    return val
            except (OSError, ValueError):
                return None
        if metrics and self.baseline_key and self.baseline_key in metrics and metrics[self.baseline_key] is not None:
            return float(metrics[self.baseline_key])
        return None

    def check(
        self,
        *,
        done: int,
        metrics: Mapping[str, Any],
        k: int | None = None,
        total: int | None = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        n = int(done)
        if n <= 0:
            return False, "", {}
        base = self.resolve_baseline(metrics)
        if base is None:
            return False, "", {}

        cur_val: float | None = None
        if self.metric in metrics and metrics[self.metric] is not None:
            cur_val = float(metrics[self.metric])
        elif k is not None:
            cur_val = float(k) / float(n)
        if cur_val is None:
            return False, "", {}

        scale = float(self.scale)
        cur_pp = cur_val * scale
        base_pp = base * scale
        target_pp = base_pp + float(self.min_delta_pp)
        delta_pp = cur_pp - base_pp

        detail: dict[str, Any] = {
            "metric": self.metric,
            "done": n,
            "total": int(total) if total is not None else None,
            "cur_pp": round(cur_pp, 4),
            "baseline_pp": round(base_pp, 4),
            "delta_pp": round(delta_pp, 4),
            "min_delta_pp": float(self.min_delta_pp),
            "target_pp": round(target_pp, 4),
        }

        # 1. Zero-false-positive mathematical impossibility check (bounded [0, 1] accuracy)
        if (
            self.check_impossible
            and k is not None
            and total is not None
            and int(total) >= n
            and int(total) > 0
            and scale > 0
        ):
            rem = int(total) - n
            max_possible_pp = (float(int(k) + rem) / float(int(total))) * scale
            detail["max_possible_pp"] = round(max_possible_pp, 4)
            if max_possible_pp + 1e-9 < target_pp:
                reason = (
                    f"{self.metric}={cur_pp:.2f}% ({k}/{n}) vs baseline={base_pp:.2f}%: "
                    f"max_possible={max_possible_pp:.2f}% < target={target_pp:.2f}% "
                    f"(min_delta={self.min_delta_pp:+.2f}pp, mathematically impossible with {rem} left)"
                )
                return True, reason, detail

        if n < int(self.min_samples):
            return False, "", detail

        # 2. Optional Wilson upper-CI futility check (statistical certification)
        if self.wilson_alpha is not None and k is not None and scale > 0:
            z = _z_for_alpha(self.wilson_alpha)
            lo, hi = wilson_ci(int(k), n, z=z)
            hi_pp = hi * scale
            detail["wilson_ci_lo_pp"] = round(lo * scale, 4)
            detail["wilson_ci_hi_pp"] = round(hi_pp, 4)
            if hi_pp + 1e-9 < target_pp:
                reason = (
                    f"{self.metric}={cur_pp:.2f}% ({k}/{n}, Wilson upper={hi_pp:.2f}% at alpha={self.wilson_alpha}) "
                    f"< target={target_pp:.2f}% (baseline={base_pp:.2f}%, min_delta={self.min_delta_pp:+.2f}pp)"
                )
                return True, reason, detail
            return False, "", detail

        # 3. Direct cumulative pp threshold after `min_samples`
        if delta_pp + 1e-9 < float(self.min_delta_pp):
            reason = (
                f"{self.metric}={cur_pp:.2f}% vs baseline={base_pp:.2f}% "
                f"(cum_delta={delta_pp:+.2f}pp < min_delta={self.min_delta_pp:+.2f}pp after n={n})"
            )
            return True, reason, detail

        return False, "", detail


@dataclass
class _RegisteredGate:
    name: str
    kind: str  # "pp" | "declarative" | "fn"
    min_samples: int = 1
    pp_gate: DeltaPpGate | None = None
    gate: Gate | None = None
    baselines: Mapping[str, Any] | None = None
    fn: Callable[..., Any] | None = None


class ArmNoGoMonitor:
    """Per-arm live NO-GO gate registry usable inside evaluation loops or callbacks.

    Example::

        nogo = ArmNoGoMonitor(arm="bridgekv_full", scope="run", total=50)
        nogo.register_pp_gate(
            "qa2_min_gain",
            metric="acc",
            baseline=0.56,      # e.g. base_prophetkv
            min_delta_pp=-2.0,  # must stay within -2pp (or +2.0 for strict gain)
            min_samples=20,
            check_impossible=True,
        )
        for i, rec in enumerate(stream, 1):
            hits += int(rec["ok"])
            nogo.observe(done=i, metrics={"acc": hits / i}, k=hits, total=50)
    """

    def __init__(
        self,
        arm: str = "",
        *,
        scope: str | None = None,
        group: str | None = None,
        total: int | None = None,
        signal_path: str | None = None,
        auto_exit: bool = False,
        on_trigger: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.arm = str(arm or os.environ.get(NOGO_JOB_ENV) or "").strip()
        self.scope = _normalize_scope(scope)
        self.group = str(group if group is not None else (os.environ.get(NOGO_GROUP_ENV) or "")).strip()
        self.total = int(total) if total is not None else None
        self.signal_path = nogo_signal_path(signal_path)
        self.auto_exit = bool(auto_exit)
        self.on_trigger = on_trigger
        self._gates: list[_RegisteredGate] = []
        self.triggered_payload: dict[str, Any] | None = None

    def register_pp_gate(
        self,
        name: str,
        *,
        metric: str = "acc",
        baseline: float | None = None,
        baseline_file: str | None = None,
        baseline_key: str | None = None,
        min_delta_pp: float = 0.0,
        min_samples: int = 10,
        scale: float = 100.0,
        check_impossible: bool = True,
        wilson_alpha: float | None = None,
    ) -> DeltaPpGate:
        """Register a cumulative percentage-point gain/drop kill-gate."""
        g = DeltaPpGate(
            name=name,
            metric=metric,
            baseline=baseline,
            baseline_file=baseline_file,
            baseline_key=baseline_key,
            min_delta_pp=min_delta_pp,
            min_samples=min_samples,
            scale=scale,
            check_impossible=check_impossible,
            wilson_alpha=wilson_alpha,
        )
        self._gates.append(_RegisteredGate(name=name, kind="pp", min_samples=1, pp_gate=g))
        return g

    def register_gate(
        self,
        gate: Gate,
        *,
        baselines: Mapping[str, Any] | None = None,
        min_samples: int = 1,
    ) -> Gate:
        """Register a declarative `velarun.pipeline.Gate` (triggers NO-GO when required gate fails)."""
        self._gates.append(
            _RegisteredGate(
                name=gate.name,
                kind="declarative",
                min_samples=max(1, int(min_samples)),
                gate=gate,
                baselines=baselines,
            )
        )
        return gate

    def register_fn(
        self,
        name: str,
        fn: Callable[[int, Mapping[str, Any]], tuple[bool, str] | bool],
        *,
        min_samples: int = 1,
    ) -> None:
        """Register a custom predicate `fn(done, metrics) -> (triggered_nogo, reason)` or `bool`."""
        self._gates.append(
            _RegisteredGate(name=name, kind="fn", min_samples=max(1, int(min_samples)), fn=fn)
        )

    def _fire(self, *, gate: str, reason: str, metrics: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = signal_nogo(
            reason,
            gate=gate,
            scope=self.scope,
            group=self.group,
            job=self.arm,
            metrics=metrics,
            signal_path=self.signal_path or None,
            exit_process=False,
        )
        self.triggered_payload = payload
        if self.on_trigger is not None:
            try:
                self.on_trigger(payload)
            except Exception:
                pass
        if self.auto_exit:
            sys.exit(NOGO_EXIT_CODE)
        raise NoGoTriggeredError(payload)

    def trigger(
        self,
        reason: str,
        *,
        gate: str = "manual",
        metrics: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Explicitly fire a dynamic NO-GO verdict immediately."""
        return self._fire(gate=gate, reason=reason, metrics=metrics)

    def check_external(self) -> dict[str, Any] | None:
        """Check if a sibling arm already triggered NO-GO for this run/group."""
        ext = is_nogo_triggered(self.signal_path or None, group=self.group)
        if ext is not None:
            self.triggered_payload = ext
            if self.auto_exit:
                sys.exit(NOGO_EXIT_CODE)
            raise NoGoTriggeredError(ext)
        return None

    def observe(
        self,
        *,
        done: int,
        metrics: Mapping[str, Any] | None = None,
        k: int | None = None,
        total: int | None = None,
        check_external: bool = True,
    ) -> None:
        """Evaluate all registered gates against the latest cumulative metrics."""
        if check_external and self.signal_path:
            self.check_external()
        m = dict(metrics or {})
        eff_total = int(total) if total is not None else self.total
        n = int(done)

        for rg in self._gates:
            if rg.kind == "pp" and rg.pp_gate is not None:
                fired, reason, detail = rg.pp_gate.check(done=n, metrics=m, k=k, total=eff_total)
                if fired:
                    self._fire(gate=rg.name, reason=reason, metrics={**m, **detail})
            elif rg.kind == "declarative" and rg.gate is not None:
                if n < rg.min_samples:
                    continue
                rep = evaluate_gates([rg.gate], m, rg.baselines)
                if not rep["all_passed"]:
                    failed_clauses = [
                        c["detail"]
                        for r in rep["results"]
                        for c in r["clauses"]
                        if not c["passed"]
                    ]
                    reason = "; ".join(failed_clauses) or f"declarative gate {rg.name!r} failed"
                    self._fire(gate=rg.name, reason=reason, metrics={"done": n, **m})
            elif rg.kind == "fn" and rg.fn is not None:
                if n < rg.min_samples:
                    continue
                res = rg.fn(n, m)
                if isinstance(res, tuple):
                    fired_b, rsn = bool(res[0]), str(res[1] or "")
                else:
                    fired_b, rsn = bool(res), ""
                if fired_b:
                    self._fire(
                        gate=rg.name,
                        reason=rsn or f"custom gate {rg.name!r} triggered at done={n}",
                        metrics={"done": n, **m},
                    )

    def __enter__(self) -> "ArmNoGoMonitor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is NoGoTriggeredError and self.auto_exit:
            sys.exit(NOGO_EXIT_CODE)
        return False


__all__ = [
    "ArmNoGoMonitor",
    "DeltaPpGate",
    "NOGO_EXIT_CODE",
    "NOGO_GROUP_ENV",
    "NOGO_JOB_ENV",
    "NOGO_SCOPE_ENV",
    "NOGO_SIGNAL_ENV",
    "NoGoTriggeredError",
    "VALID_NOGO_SCOPES",
    "is_nogo_triggered",
    "nogo_signal_path",
    "read_nogo_signal",
    "signal_nogo",
]
