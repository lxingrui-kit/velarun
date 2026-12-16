"""Declarative metric gate evaluation for experiment rounds & CI quality checks.

Pure, dependency-free gate evaluation supporting:
  - Absolute clauses: `"acc >= 0.85"`, `"latency_ms < 50"`, `"loss <= 1.2"`
  - Relative (`Versus`) clauses against a baseline metric map:
      `Gate("no_regression", Versus("acc", "baseline", op=">=", margin=-0.01))`
  - Compound gates (all clauses must hold) with structured pass/fail explanations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import operator
import re
from typing import Any, Callable, Mapping, Sequence

_OPS: dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}

_CLAUSE_RE = re.compile(
    r"^\s*([A-Za-z0-9_.\-/]+)\s*(>=|<=|==|!=|>|<)\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$"
)


@dataclass(frozen=True)
class Versus:
    """Relative comparison: `metrics[metric] <op> baselines[ref_metric] + margin`."""

    metric: str
    ref_metric: str | None = None
    op: str = ">="
    margin: float = 0.0
    ref_group: str = "baseline"

    def evaluate(
        self,
        metrics: Mapping[str, Any],
        baselines: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> tuple[bool, str]:
        if self.op not in _OPS:
            return False, f"unsupported operator {self.op!r}"
        if self.metric not in metrics or metrics[self.metric] is None:
            return False, f"missing metric {self.metric!r}"
        ref_map = (baselines or {}).get(self.ref_group) if baselines else None
        if ref_map is None and baselines and self.metric in baselines:
            # Allow flat baseline dict `{metric: val}` as shorthand
            ref_map = baselines  # type: ignore[assignment]
        ref_key = self.ref_metric or self.metric
        if not isinstance(ref_map, Mapping) or ref_key not in ref_map or ref_map[ref_key] is None:
            return False, f"missing baseline {self.ref_group}.{ref_key}"
        lhs = float(metrics[self.metric])
        rhs = float(ref_map[ref_key]) + float(self.margin)
        ok = _OPS[self.op](lhs, rhs)
        sign = f"{self.margin:+g}" if self.margin != 0 else ""
        return ok, f"{self.metric}={lhs:.4g} {self.op} {self.ref_group}.{ref_key}{sign} ({rhs:.4g})"


@dataclass(frozen=True)
class Gate:
    """Named gate bundling one or more clauses (str expressions or `Versus` objects)."""

    name: str
    clauses: tuple[str | Versus, ...] = field(default_factory=tuple)
    required: bool = True
    description: str = ""

    def __init__(
        self,
        name: str,
        clauses: str | Versus | Sequence[str | Versus],
        *,
        required: bool = True,
        description: str = "",
    ) -> None:
        object.__setattr__(self, "name", str(name))
        if isinstance(clauses, (str, Versus)):
            norm: tuple[str | Versus, ...] = (clauses,)
        else:
            norm = tuple(clauses)
        object.__setattr__(self, "clauses", norm)
        object.__setattr__(self, "required", bool(required))
        object.__setattr__(self, "description", str(description))


def parse_clause(expr: str) -> tuple[str, str, float]:
    """Parse `'metric >= 0.85'` into `(metric_name, op_str, threshold_float)`."""
    m = _CLAUSE_RE.match(str(expr or ""))
    if not m:
        raise ValueError(f"Invalid gate clause syntax: {expr!r}")
    return m.group(1), m.group(2), float(m.group(3))


def clause_holds(
    clause: str | Versus,
    metrics: Mapping[str, Any],
    baselines: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[bool, str]:
    """Evaluate a single clause (`str` or `Versus`) against `metrics` (+ optional `baselines`)."""
    if isinstance(clause, Versus):
        return clause.evaluate(metrics, baselines)
    metric, op, thresh = parse_clause(clause)
    if metric not in metrics or metrics[metric] is None:
        return False, f"missing metric {metric!r}"
    val = float(metrics[metric])
    ok = _OPS[op](val, thresh)
    return ok, f"{metric}={val:.4g} {op} {thresh:.4g}"


def evaluate_gates(
    gates: Sequence[Gate],
    metrics: Mapping[str, Any],
    baselines: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate all gates and return a structured report `{all_passed, n_passed, n_failed, results}`."""
    results: list[dict[str, Any]] = []
    n_passed = 0
    n_failed_req = 0
    for g in gates:
        clause_details: list[dict[str, Any]] = []
        g_ok = True
        for cl in g.clauses:
            ok, detail = clause_holds(cl, metrics, baselines)
            clause_details.append({"passed": ok, "detail": detail})
            if not ok:
                g_ok = False
        if g_ok:
            n_passed += 1
        elif g.required:
            n_failed_req += 1
        results.append({
            "name": g.name,
            "passed": g_ok,
            "required": g.required,
            "description": g.description,
            "clauses": clause_details,
        })
    return {
        "all_passed": n_failed_req == 0,
        "n_gates": len(gates),
        "n_passed": n_passed,
        "n_failed_required": n_failed_req,
        "results": results,
    }
