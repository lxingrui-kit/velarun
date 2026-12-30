"""Declarative, strongly-typed multi-arm experiment runner (100% backend-agnostic).

Offloads repetitive, bug-prone probe boilerplate (resume, config_sig hashing, arm grouping,
typed grading contracts, FP64 ROUND_HALF_EVEN aggregation, paired McNemar / Wilson CI tables,
atomic JSON + Markdown Verdict emission, and per-arm heap/scope cleanup) into a single
battle-tested VelaRun primitive — with ZERO coupling to `celeris`, `vllm`, or any inference library.

Typical probe script shrinks from ~500+ lines of fragile glue to ~80 lines of pure research logic:
  1. `load_items() -> list[EvalItem]`
  2. `generate_arm(arm, pending_items, emit_output)`  (plug in Celeris, vLLM, HF, API, etc.)
  3. `grade_item(item, output, arm) -> GradeResult`    (strict typed dataclass — kills key typos!)
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field, is_dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import gc
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from velarun.pipeline.eval_runner import run_resumable_eval
from velarun.worker.io import atomic_write_text
from velarun.worker.sandbox import ScopedHookGroup, ScopedPatchGroup
from velarun.worker.stats import exact_mcnemar_two_sided, wilson_ci
from velarun.worker.torch_guard import trim_host_heap


# ---------------------------------------------------------------------------
# Exact FP64 rounding & JSON sanitization (numerical-reporting-protocol)
# ---------------------------------------------------------------------------


def round_half_even(value: float, ndigits: int = 2) -> float:
    """Round an FP64 value ONCE using exact `Decimal` `ROUND_HALF_EVEN` semantics."""
    fv = float(value)
    if not math.isfinite(fv):
        return fv
    q = Decimal("1") if int(ndigits) <= 0 else Decimal("1." + "0" * int(ndigits))
    return float(Decimal(str(fv)).quantize(q, rounding=ROUND_HALF_EVEN))


def sanitize_json(obj: Any) -> Any:
    """Recursively convert Python/Path/dataclass/NaN/Tensor/ndarray objects into valid strict JSON."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return sanitize_json(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [sanitize_json(x) for x in sorted(obj, key=str)]
    # Duck-typed PyTorch Tensor / NumPy scalar or ndarray without importing torch/numpy!
    if hasattr(obj, "detach") and callable(obj.detach) and hasattr(obj, "cpu"):
        try:
            t = obj.detach().cpu()
            return sanitize_json(t.item() if int(t.numel()) == 1 else t.tolist())
        except Exception:
            return str(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return sanitize_json(obj.tolist())
        except Exception:
            return str(obj)
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return sanitize_json(obj.item())
        except Exception:
            return str(obj)
    return str(obj)


# ---------------------------------------------------------------------------
# Strongly-typed experiment contracts (eliminates silent dict-key typos!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalItem:
    """One declarative evaluation item shared across arms & fused into one flat batch.

    `bench` / `group` are pure aggregation metadata (NEVER execution barriers): items with
    different `max_new_tokens` (e.g. Y/N=8, RULER=32, GSM8K=256) and `prefill_group`s fuse
    seamlessly into ONE engine call without `sub=X/12` micro-batch fragmentation.
    """

    id: str
    prompt: Any
    group: str = "default"
    bench: str = ""
    max_new_tokens: int | None = None
    prefill_group: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.id or "").strip():
            raise ValueError("EvalItem.id must be a non-empty string")
        if self.bench and self.group == "default":
            object.__setattr__(self, "group", str(self.bench))
        elif not self.bench:
            object.__setattr__(self, "bench", str(self.group))
        if self.max_new_tokens is not None and int(self.max_new_tokens) <= 0:
            raise ValueError(f"EvalItem.max_new_tokens must be > 0, got {self.max_new_tokens!r}")


@dataclass(frozen=True)
class ArmSpec:
    """One experimental arm / intervention configuration.

    `decode_compatible=True` (default): arm only modifies prompt/prefill state (no global
    decode-time model hooks) and is automatically fused with all other `decode_compatible`
    arms into ONE flat batch! Set `decode_compatible=False` ONLY when attaching global
    decode-time hooks/patches that require per-arm RAII isolation.
    """

    name: str
    description: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    is_baseline: bool = False
    decode_compatible: bool = True
    fidelity_note: str = ""

    def __post_init__(self) -> None:
        if not str(self.name or "").strip():
            raise ValueError("ArmSpec.name must be a non-empty string")


@dataclass(frozen=True)
class FusedEvalTask:
    """One `(arm, item)` unit inside a unified fused flat batch (zero backend coupling)."""

    id: str
    arm: ArmSpec
    item: EvalItem
    bench: str
    max_new_tokens: int | None = None
    prefill_group: str | None = None

    def to_prompt_dict(self) -> dict[str, Any]:
        """Convert to a flat declarative prompt dict consumable directly by Celeris/vLLM/HF."""
        d: dict[str, Any] = dict(self.item.prompt) if isinstance(self.item.prompt, Mapping) else {"prompt": self.item.prompt}
        d["id"] = self.id
        d["arm"] = self.arm.name
        d["bench"] = self.bench
        if self.max_new_tokens is not None and "max_new_tokens" not in d:
            d["max_new_tokens"] = int(self.max_new_tokens)
        pg = self.prefill_group if self.prefill_group is not None else self.arm.name
        if pg is not None and "prefill_group" not in d:
            d["prefill_group"] = pg
        return d


@dataclass
class GradeResult:
    """Strongly-typed per-item grading result.

    Eliminates silent dict-key bugs (e.g. reading `gr.get("strict_follow_all")` when a
    grader returned `"strict_all"`): `ArmExperimentRunner` validates every grader return
    is an instance of `GradeResult`.
    """

    passed: bool
    strict_all: bool | None = None
    score: float | None = None
    valid: bool = True
    metrics: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise TypeError(f"GradeResult.passed must be bool, got {type(self.passed).__name__}: {self.passed!r}")
        if self.strict_all is not None and not isinstance(self.strict_all, bool):
            raise TypeError(
                f"GradeResult.strict_all must be bool | None, got {type(self.strict_all).__name__}"
            )
        if not isinstance(self.valid, bool):
            raise TypeError(f"GradeResult.valid must be bool, got {type(self.valid).__name__}")
        if self.score is not None:
            self.score = float(self.score)
        clean_metrics: dict[str, float] = {}
        for k, v in (self.metrics or {}).items():
            if isinstance(v, bool):
                clean_metrics[str(k)] = 1.0 if v else 0.0
            elif isinstance(v, (int, float)):
                clean_metrics[str(k)] = float(v)
            else:
                raise TypeError(
                    f"GradeResult.metrics[{k!r}] must be numeric/bool, got {type(v).__name__}"
                )
        self.metrics = clean_metrics

    @property
    def effective_strict_all(self) -> bool:
        return bool(self.passed if self.strict_all is None else self.strict_all)


@dataclass
class ArmRunContext:
    """Per-arm scoped RAII context passed optionally to `generate_arm_fn`."""

    arm: ArmSpec
    patches: ScopedPatchGroup
    hooks: ScopedHookGroup
    audit_info: dict[str, Any] = field(default_factory=dict)

    def record_audit(self, **fields: Any) -> None:
        """Record live execution proof (e.g. `decode_attn_calls=`, `mode=`) printed to console."""
        for k, v in fields.items():
            self.audit_info[str(k)] = v


@dataclass
class ArmSummary:
    """Aggregated FP64 statistics for one arm (rounded once at display boundary)."""

    arm: str
    n_total: int
    n_passed: int
    n_strict: int
    n_valid: int
    pass_rate_pct: float
    strict_rate_pct: float
    valid_rate_pct: float
    wilson_lo_pct: float
    wilson_hi_pct: float
    mean_score: float | None = None
    extra_metrics: dict[str, float] = field(default_factory=dict)
    by_group: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class PairedComparison:
    """Paired exact McNemar comparison of `candidate_arm` vs `baseline_arm`."""

    candidate_arm: str
    baseline_arm: str
    group: str
    metric_key: str
    n_paired: int
    candidate_pct: float
    baseline_pct: float
    delta_pp: float
    wins: int
    losses: int
    mcnemar_p: float


@dataclass
class ExperimentReport:
    """Complete structured report returned by `ArmExperimentRunner.run()`."""

    experiment_name: str
    model_id: str
    config_sig: str
    baseline_arm: str
    arms: list[str]
    arm_summaries: dict[str, ArmSummary]
    comparisons: list[PairedComparison]
    elapsed_s: float
    out_json_path: str
    verdict_md_path: str | None
    n_done: int
    n_expected: int
    records: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pure-FP64 aggregation, paired McNemar, and Verdict Markdown renderer
# ---------------------------------------------------------------------------


def _aggregate_subset(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n_total": 0,
            "n_passed": 0,
            "n_strict": 0,
            "n_valid": 0,
            "pass_rate_pct": 0.0,
            "strict_rate_pct": 0.0,
            "valid_rate_pct": 0.0,
            "wilson_lo_pct": 0.0,
            "wilson_hi_pct": 0.0,
            "mean_score": None,
            "extra_metrics": {},
        }
    n_pass = sum(1 for r in rows if bool(r.get("passed")))
    n_strict = sum(1 for r in rows if bool(r.get("strict_all", r.get("passed"))))
    n_valid = sum(1 for r in rows if bool(r.get("valid", True)))

    # Keep exact FP64 until final round-once display boundary!
    p_pct = 100.0 * float(n_pass) / float(n)
    s_pct = 100.0 * float(n_strict) / float(n)
    v_pct = 100.0 * float(n_valid) / float(n)
    w_lo, w_hi = wilson_ci(n_pass, n)

    scores = [float(r["score"]) for r in rows if r.get("score") is not None and math.isfinite(float(r["score"]))]
    mean_score = round_half_even(sum(scores) / float(len(scores)), 4) if scores else None

    metric_buckets: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        m = r.get("metrics")
        if isinstance(m, Mapping):
            for mk, mv in m.items():
                if isinstance(mv, (int, float)) and not isinstance(mv, bool) and math.isfinite(float(mv)):
                    metric_buckets[str(mk)].append(float(mv))
    extra_means = {
        mk: round_half_even(sum(vs) / float(len(vs)), 4)
        for mk, vs in sorted(metric_buckets.items())
        if vs
    }
    return {
        "n_total": n,
        "n_passed": n_pass,
        "n_strict": n_strict,
        "n_valid": n_valid,
        "pass_rate_pct": round_half_even(p_pct, 2),
        "strict_rate_pct": round_half_even(s_pct, 2),
        "valid_rate_pct": round_half_even(v_pct, 2),
        "wilson_lo_pct": round_half_even(100.0 * w_lo, 2),
        "wilson_hi_pct": round_half_even(100.0 * w_hi, 2),
        "mean_score": mean_score,
        "extra_metrics": extra_means,
    }


def summarize_experiment_records(
    records: Sequence[dict[str, Any]],
    arm_names: Sequence[str],
    *,
    baseline_arm: str | None = None,
    primary_metric: str = "passed",
) -> tuple[dict[str, ArmSummary], list[PairedComparison]]:
    """Aggregate exact FP64 per-arm summaries & paired two-sided McNemar comparisons."""
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_arm_item: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    all_groups: list[str] = []
    seen_groups: set[str] = set()

    for r in records:
        arm = str(r.get("arm") or "")
        iid = str(r.get("item_id") or r.get("id") or "")
        grp = str(r.get("group") or "default")
        by_arm[arm].append(r)
        by_arm_item[arm][iid] = r
        if grp not in seen_groups:
            seen_groups.add(grp)
            all_groups.append(grp)

    summaries: dict[str, ArmSummary] = {}
    for arm in arm_names:
        arm_rows = by_arm.get(arm, [])
        agg = _aggregate_subset(arm_rows)
        grp_map: dict[str, dict[str, Any]] = {}
        if len(all_groups) > 1:
            for g in all_groups:
                g_rows = [r for r in arm_rows if str(r.get("group") or "default") == g]
                if g_rows:
                    grp_map[g] = _aggregate_subset(g_rows)
        summaries[arm] = ArmSummary(
            arm=arm,
            n_total=agg["n_total"],
            n_passed=agg["n_passed"],
            n_strict=agg["n_strict"],
            n_valid=agg["n_valid"],
            pass_rate_pct=agg["pass_rate_pct"],
            strict_rate_pct=agg["strict_rate_pct"],
            valid_rate_pct=agg["valid_rate_pct"],
            wilson_lo_pct=agg["wilson_lo_pct"],
            wilson_hi_pct=agg["wilson_hi_pct"],
            mean_score=agg["mean_score"],
            extra_metrics=agg["extra_metrics"],
            by_group=grp_map,
        )

    base = baseline_arm if (baseline_arm and baseline_arm in by_arm_item) else (arm_names[0] if arm_names else "")
    comparisons: list[PairedComparison] = []
    if base and base in by_arm_item:
        groups_to_compare = ["ALL"] + (all_groups if len(all_groups) > 1 else [])
        for cand in arm_names:
            if cand == base or cand not in by_arm_item:
                continue
            shared_all = sorted(set(by_arm_item[cand].keys()) & set(by_arm_item[base].keys()))
            for grp in groups_to_compare:
                if grp == "ALL":
                    shared = shared_all
                else:
                    shared = [
                        iid for iid in shared_all
                        if str(by_arm_item[cand][iid].get("group") or "default") == grp
                    ]
                if not shared:
                    continue
                c_bits = [bool(by_arm_item[cand][iid].get(primary_metric)) for iid in shared]
                b_bits = [bool(by_arm_item[base][iid].get(primary_metric)) for iid in shared]
                n_p = len(shared)
                wins = sum(1 for c, b in zip(c_bits, b_bits) if c and not b)
                losses = sum(1 for c, b in zip(c_bits, b_bits) if (not c) and b)
                c_pct_raw = 100.0 * float(sum(c_bits)) / float(n_p)
                b_pct_raw = 100.0 * float(sum(b_bits)) / float(n_p)
                comparisons.append(
                    PairedComparison(
                        candidate_arm=cand,
                        baseline_arm=base,
                        group=grp,
                        metric_key=primary_metric,
                        n_paired=n_p,
                        candidate_pct=round_half_even(c_pct_raw, 2),
                        baseline_pct=round_half_even(b_pct_raw, 2),
                        delta_pp=round_half_even(c_pct_raw - b_pct_raw, 2),
                        wins=wins,
                        losses=losses,
                        mcnemar_p=exact_mcnemar_two_sided(wins, losses),
                    )
                )
    return summaries, comparisons


def render_experiment_verdict_md(
    report: ExperimentReport,
    *,
    title: str | None = None,
    extra_sections: Sequence[tuple[str, str]] = (),
) -> str:
    """Render a clean, reproducible Markdown verdict table with exact FP64 rates & McNemar p-values."""
    hdr = title or f"{report.experiment_name} Verdict"
    lines: list[str] = [
        f"# {hdr}",
        "",
        f"- **Model**: `{report.model_id or 'unspecified'}`",
        f"- **Config Sig**: `{report.config_sig}` | **Baseline**: `{report.baseline_arm}`",
        f"- **Completed**: `{report.n_done}/{report.n_expected}` records in `{report.elapsed_s:.1f}s`",
        "",
        "## 1. Overall Arm Summary",
        "",
    ]

    # Collect extra metric keys shared across summaries
    extra_keys: list[str] = []
    for arm in report.arms:
        s = report.arm_summaries.get(arm)
        if s is not None:
            for k in s.extra_metrics:
                if k not in extra_keys:
                    extra_keys.append(k)

    cols = ["Arm", "N", "Pass% (95% Wilson CI)", "Strict%", "Valid%"] + extra_keys
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] + ["---:" for _ in cols[1:]]) + "|")
    for arm in report.arms:
        s = report.arm_summaries.get(arm)
        if s is None:
            continue
        row = [
            f"`{arm}`",
            str(s.n_total),
            f"**{s.pass_rate_pct:.2f}%** [{s.wilson_lo_pct:.2f}, {s.wilson_hi_pct:.2f}]",
            f"{s.strict_rate_pct:.2f}%",
            f"{s.valid_rate_pct:.2f}%",
        ]
        for k in extra_keys:
            v = s.extra_metrics.get(k)
            row.append(f"{v:.4f}" if v is not None else "-")
        lines.append("| " + " | ".join(row) + " |")

    # Per-group breakdown if multiple groups exist
    groups: list[str] = []
    for arm in report.arms:
        s = report.arm_summaries.get(arm)
        if s is not None:
            for g in s.by_group:
                if g not in groups:
                    groups.append(g)
    if len(groups) > 1:
        lines.extend(["", "## 2. Per-Group Breakdown (Pass%)", ""])
        lines.append("| Arm | " + " | ".join(groups) + " |")
        lines.append("|---|" + "|".join(["---:" for _ in groups]) + "|")
        for arm in report.arms:
            s = report.arm_summaries.get(arm)
            if s is None:
                continue
            vals = [
                f"{s.by_group[g]['pass_rate_pct']:.2f}% ({s.by_group[g]['n_total']})"
                if g in s.by_group
                else "-"
                for g in groups
            ]
            lines.append(f"| `{arm}` | " + " | ".join(vals) + " |")

    if report.comparisons:
        sec_idx = 3 if len(groups) > 1 else 2
        lines.extend(["", f"## {sec_idx}. Paired Exact McNemar Tests (vs `{report.baseline_arm}`)", ""])
        lines.append("| Candidate | Group | N | Cand% | Base% | Δ (pp) | +Wins / -Losses | Exact McNemar p |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for c in report.comparisons:
            lines.append(
                f"| `{c.candidate_arm}` | `{c.group}` | {c.n_paired} | "
                f"{c.candidate_pct:.2f}% | {c.baseline_pct:.2f}% | "
                f"**{c.delta_pp:+.2f}** | +{c.wins} / -{c.losses} | `{c.mcnemar_p:.4g}` |"
            )

    for sec_title, sec_body in extra_sections:
        lines.extend(["", f"## {sec_title}", "", sec_body.rstrip()])

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# ArmExperimentRunner (backend-agnostic declarative runner)
# ---------------------------------------------------------------------------


def _coerce_arms(arms: Sequence[ArmSpec | str]) -> list[ArmSpec]:
    out: list[ArmSpec] = []
    seen: set[str] = set()
    for a in arms:
        spec = ArmSpec(name=str(a)) if isinstance(a, str) else a
        if spec.name in seen:
            raise ValueError(f"Duplicate ArmSpec.name={spec.name!r}")
        seen.add(spec.name)
        out.append(spec)
    if not out:
        raise ValueError("ArmExperimentRunner requires at least one ArmSpec")
    return out


def _coerce_items(items: Sequence[EvalItem]) -> list[EvalItem]:
    out: list[EvalItem] = []
    seen: set[str] = set()
    for it in items:
        if not isinstance(it, EvalItem):
            raise TypeError(f"Expected EvalItem, got {type(it).__name__}")
        if it.id in seen:
            raise ValueError(f"Duplicate EvalItem.id={it.id!r}")
        seen.add(it.id)
        out.append(it)
    return out


def _invoke_generate_arm(
    fn: Callable[..., Any],
    arm: ArmSpec,
    pending_items: list[EvalItem],
    emit_output: Callable[[EvalItem, Any], None],
    arm_ctx: ArmRunContext,
) -> Any:
    """Invoke user's `generate_arm_fn` supporting 2-, 3-, or 4-argument signatures."""
    try:
        sig = inspect.signature(fn)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        kw_names = {p.name for p in sig.parameters.values()}
    except (TypeError, ValueError):
        return fn(arm, pending_items, emit_output)

    if has_varargs or len(params) >= 4:
        return fn(arm, pending_items, emit_output, arm_ctx)
    if len(params) == 3:
        if has_varkw or "ctx" in kw_names or "arm_ctx" in kw_names:
            kw_key = "arm_ctx" if "arm_ctx" in kw_names else ("ctx" if "ctx" in kw_names else None)
            if kw_key is not None and params[2].name != kw_key:
                return fn(arm, pending_items, emit_output, **{kw_key: arm_ctx})
        return fn(arm, pending_items, emit_output)
    if len(params) == 2:
        return fn(arm, pending_items)
    return fn(arm, pending_items, emit_output)


class ArmExperimentRunner:
    """Declarative, strongly-typed multi-arm experiment runner with resumable eval & FP64 verdicts.

    100% independent of `celeris`, `vllm`, or any inference engine: pass any backend inside
    `generate_arm_fn`.
    """

    def __init__(
        self,
        experiment_name: str,
        out_dir: str | Path,
        *,
        model_id: str = "",
        tag: str | None = None,
        baseline_arm: str | None = None,
        primary_metric: str = "passed",
        extra_sig: dict[str, Any] | None = None,
        item_resume: bool = True,
        partial_heartbeat: bool = True,
        heartbeat_interval_s: float = 60.0,
        trim_between_arms: bool = True,
        write_verdict_md: bool = True,
    ) -> None:
        self.experiment_name = str(experiment_name).strip()
        if not self.experiment_name:
            raise ValueError("experiment_name must be non-empty")
        self.out_dir = Path(out_dir)
        self.model_id = str(model_id or "")
        self.tag = str(tag or self.experiment_name).strip()
        self.baseline_arm = baseline_arm
        self.primary_metric = str(primary_metric or "passed")
        self.extra_sig = dict(extra_sig or {})
        self.item_resume = bool(item_resume)
        self.partial_heartbeat = bool(partial_heartbeat)
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        self.trim_between_arms = bool(trim_between_arms)
        self.write_verdict_md = bool(write_verdict_md)

    def _compute_config_sig(self, arms: Sequence[ArmSpec], items: Sequence[EvalItem]) -> str:
        payload = {
            "experiment": self.experiment_name,
            "model_id": self.model_id,
            "arms": [{"name": a.name, "config": a.config} for a in arms],
            "item_ids": [it.id for it in items],
            "extra": self.extra_sig,
        }
        raw = json.dumps(sanitize_json(payload), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def run(
        self,
        items: Sequence[EvalItem],
        arms: Sequence[ArmSpec | str],
        generate_arm_fn: Callable[..., Any] | None = None,
        grade_fn: Callable[..., GradeResult] | None = None,
        *,
        generate_fused_fn: Callable[..., Any] | None = None,
        extra_payload: dict[str, Any] | None = None,
        extra_verdict_sections: Sequence[tuple[str, str]] = (),
        verdict_title: str | None = None,
    ) -> ExperimentReport:
        """Execute all `(arm, item)` pairs with resumable persistence, automatic flat-batch fusion, and typed grading.

        When `generate_fused_fn` is provided, all `decode_compatible=True` arms × all benches are
        fused into ONE flat `list[FusedEvalTask]` call (eliminating `sub=X/12` fragmentation!),
        while `decode_compatible=False` arms run per-arm inside RAII hook/patch scopes via
        `generate_arm_fn`.
        """
        if grade_fn is None:
            raise ValueError("ArmExperimentRunner.run() requires `grade_fn`")
        if generate_arm_fn is None and generate_fused_fn is None:
            raise ValueError("ArmExperimentRunner.run() requires `generate_fused_fn` or `generate_arm_fn`")
        t0 = time.perf_counter()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        norm_items = _coerce_items(items)
        norm_arms = _coerce_arms(arms)
        arm_names = [a.name for a in norm_arms]

        # Resolve baseline arm cleanly
        base_arm = self.baseline_arm
        if not base_arm:
            marked = [a.name for a in norm_arms if a.is_baseline]
            base_arm = marked[0] if marked else arm_names[0]

        config_sig = self._compute_config_sig(norm_arms, norm_items)
        out_json = self.out_dir / f"probe_{self.tag}.json"
        verdict_md = self.out_dir / f"{self.tag.upper()}_VERDICT.md"

        # Build deterministic composite work items preserving (arm, item) order
        work_items: list[dict[str, Any]] = []
        arm_map = {a.name: a for a in norm_arms}
        item_map = {it.id: it for it in norm_items}
        for a in norm_arms:
            for it in norm_items:
                work_items.append(
                    {
                        "id": f"{a.name}__{it.id}",
                        "arm": a.name,
                        "item_id": it.id,
                        "group": it.group,
                    }
                )

        # Inspect grade_fn arity once (supports `(item, output)` or `(item, output, arm)`)
        grade_wants_arm = False
        try:
            gsig = inspect.signature(grade_fn)
            gpos = [
                p
                for p in gsig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            grade_wants_arm = (
                any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in gsig.parameters.values())
                or len(gpos) >= 3
            )
        except (TypeError, ValueError):
            grade_wants_arm = False

        def _run_pending(pending: list[dict[str, Any]], emit_record: Callable[[dict[str, Any]], None]) -> None:
            if not pending:
                return

            def _emit_graded(arm_spec: ArmSpec, ev_item: EvalItem, raw_output: Any, emitted_ids: set[str]) -> None:
                cid = f"{arm_spec.name}__{ev_item.id}"
                if cid in emitted_ids:
                    return
                gr = grade_fn(ev_item, raw_output, arm_spec) if grade_wants_arm else grade_fn(ev_item, raw_output)
                if not isinstance(gr, GradeResult):
                    raise TypeError(
                        f"grade_fn for experiment={self.experiment_name!r}, arm={arm_spec.name!r}, "
                        f"item={ev_item.id!r} MUST return `velarun.GradeResult`, got {type(gr).__name__}! "
                        "(Typed GradeResult prevents silent dict-key mismatches.)"
                    )
                emitted_ids.add(cid)
                emit_record(
                    sanitize_json(
                        {
                            "id": cid,
                            "arm": arm_spec.name,
                            "item_id": ev_item.id,
                            "group": ev_item.group,
                            "bench": ev_item.bench,
                            "passed": gr.passed,
                            "strict_all": gr.effective_strict_all,
                            "valid": gr.valid,
                            "score": gr.score,
                            "metrics": dict(gr.metrics),
                            "details": dict(gr.details),
                        }
                    )
                )

            # 1) Unified flat-batch fusion for ALL `decode_compatible=True` arms × ALL benches!
            fused_arm_names = {a.name for a in norm_arms if a.decode_compatible} if generate_fused_fn is not None else set()
            if fused_arm_names:
                fused_tasks: list[FusedEvalTask] = []
                for row in pending:
                    aname = str(row["arm"])
                    if aname not in fused_arm_names:
                        continue
                    a_sp = arm_map[aname]
                    ev_it = item_map[str(row["item_id"])]
                    fused_tasks.append(
                        FusedEvalTask(
                            id=str(row["id"]),
                            arm=a_sp,
                            item=ev_it,
                            bench=ev_it.bench,
                            max_new_tokens=ev_it.max_new_tokens,
                            prefill_group=(ev_it.prefill_group if ev_it.prefill_group is not None else a_sp.name),
                        )
                    )
                if fused_tasks:
                    fused_emitted: set[str] = set()

                    def _emit_fused(task: FusedEvalTask, raw_output: Any) -> None:
                        _emit_graded(task.arm, task.item, raw_output, fused_emitted)

                    ret_f = generate_fused_fn(fused_tasks, _emit_fused)
                    if ret_f is not None and not fused_emitted:
                        if isinstance(ret_f, Mapping):
                            for ft in fused_tasks:
                                if ft.id in ret_f:
                                    _emit_fused(ft, ret_f[ft.id])
                        elif isinstance(ret_f, Sequence) and not isinstance(ret_f, (str, bytes)):
                            if len(ret_f) != len(fused_tasks):
                                raise ValueError(
                                    f"generate_fused_fn returned {len(ret_f)} outputs for {len(fused_tasks)} fused tasks"
                                )
                            for ft, raw_out in zip(fused_tasks, ret_f):
                                _emit_fused(ft, raw_out)
                    if self.trim_between_arms:
                        gc.collect()
                        trim_host_heap()

            # 2) Per-arm RAII-isolated path for `decode_compatible=False` (or legacy `generate_arm_fn`-only) arms
            by_arm: dict[str, list[EvalItem]] = defaultdict(list)
            for row in pending:
                aname = str(row["arm"])
                if aname in fused_arm_names:
                    continue
                by_arm[aname].append(item_map[str(row["item_id"])])

            arm_audit_records: dict[str, dict[str, Any]] = {}
            for a_sp in norm_arms:
                if a_sp.fidelity_note:
                    arm_audit_records[a_sp.name] = {"fidelity_note": a_sp.fidelity_note}

            for arm_spec in norm_arms:
                sub_items = by_arm.get(arm_spec.name, [])
                if not sub_items:
                    continue
                if generate_arm_fn is None:
                    raise ValueError(
                        f"Arm {arm_spec.name!r} has decode_compatible=False (requires per-arm isolation), "
                        "but `generate_arm_fn` was not provided!"
                    )
                emitted_ids: set[str] = set()

                def _emit_output(ev_item: EvalItem, raw_output: Any) -> None:
                    _emit_graded(arm_spec, ev_item, raw_output, emitted_ids)

                with ScopedPatchGroup() as patches, ScopedHookGroup() as hooks:
                    arm_ctx = ArmRunContext(arm=arm_spec, patches=patches, hooks=hooks)
                    ret = _invoke_generate_arm(generate_arm_fn, arm_spec, sub_items, _emit_output, arm_ctx)
                    if arm_ctx.audit_info:
                        arm_audit_records.setdefault(arm_spec.name, {}).update(arm_ctx.audit_info)
                    if ret is not None and not emitted_ids:
                        if isinstance(ret, Mapping):
                            for ev_item in sub_items:
                                if ev_item.id in ret:
                                    _emit_output(ev_item, ret[ev_item.id])
                        elif isinstance(ret, Sequence) and not isinstance(ret, (str, bytes)):
                            if len(ret) != len(sub_items):
                                raise ValueError(
                                    f"generate_arm_fn({arm_spec.name!r}) returned {len(ret)} outputs "
                                    f"for {len(sub_items)} pending items"
                                )
                            for ev_item, raw_out in zip(sub_items, ret):
                                _emit_output(ev_item, raw_out)

                if self.trim_between_arms:
                    gc.collect()
                    trim_host_heap()

            for aname, ainfo in arm_audit_records.items():
                kv_s = " ".join(f"{k}={v}" for k, v in ainfo.items())
                print(f"[FidelityAudit] {self.experiment_name}::{aname} {kv_s}", flush=True)

        final_report_box: list[ExperimentReport] = []

        def _finalize(done_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
            ordered = [done_map[w["id"]] for w in work_items if w["id"] in done_map]
            elapsed_s = round_half_even(time.perf_counter() - t0, 2)
            summaries, comparisons = summarize_experiment_records(
                ordered,
                arm_names,
                baseline_arm=base_arm,
                primary_metric=self.primary_metric,
            )
            rep = ExperimentReport(
                experiment_name=self.experiment_name,
                model_id=self.model_id,
                config_sig=config_sig,
                baseline_arm=base_arm,
                arms=arm_names,
                arm_summaries=summaries,
                comparisons=comparisons,
                elapsed_s=elapsed_s,
                out_json_path=str(out_json),
                verdict_md_path=(str(verdict_md) if self.write_verdict_md else None),
                n_done=len(ordered),
                n_expected=len(work_items),
                records=ordered,
            )
            final_report_box.clear()
            final_report_box.append(rep)
            if self.write_verdict_md:
                md_text = render_experiment_verdict_md(
                    rep,
                    title=verdict_title,
                    extra_sections=extra_verdict_sections,
                )
                atomic_write_text(verdict_md, md_text)
            payload: dict[str, Any] = {
                "experiment": self.experiment_name,
                "model_id": self.model_id,
                "config_sig": config_sig,
                "baseline_arm": base_arm,
                "arms": arm_names,
                "elapsed_s": elapsed_s,
                "n_done": len(ordered),
                "n_expected": len(work_items),
                "arm_summaries": {k: asdict(v) for k, v in summaries.items()},
                "comparisons": [asdict(c) for c in comparisons],
                "records": ordered,
            }
            if extra_payload:
                payload["extra"] = extra_payload
            return sanitize_json(payload)

        run_resumable_eval(
            work_items,
            out_json,
            _run_pending,
            config_sig=config_sig,
            id_field="id",
            finalize_fn=_finalize,
            item_resume=self.item_resume,
            partial_heartbeat=self.partial_heartbeat,
            heartbeat_interval_s=self.heartbeat_interval_s,
            phase=self.tag,
        )
        assert final_report_box, "run_resumable_eval must invoke finalize_fn"
        return final_report_box[0]


__all__ = [
    "ArmExperimentRunner",
    "ArmRunContext",
    "ArmSpec",
    "ArmSummary",
    "EvalItem",
    "ExperimentReport",
    "GradeResult",
    "PairedComparison",
    "render_experiment_verdict_md",
    "round_half_even",
    "sanitize_json",
    "summarize_experiment_records",
]
