"""Performance ticket derivation, validation, Markdown rendering, and run/chain profile summarization."""
from __future__ import annotations

from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
from typing import Any, Callable, Literal, Sequence, TypedDict

from velarun._primitives import (
    atomic_write_json as _atomic_write_json,
    atomic_write_text as _atomic_write_text,
)
from velarun.profiler.analyzer import (
    ANOMALY_THRESHOLDS,
    _is_coalesced_sync_boundary,
    _is_healthy_gpu_async_wait,
    _is_healthy_gpu_for_python_overhead,
    _short_func_label,
    detect_gpu_underutilized_anomaly,
    parse_step_hb_phases,
    scan_job_log_signals,
)

_DEFAULT_GUARDRAILS = [
    "output_parity: preserve numerical/token parity against baseline on deterministic tests",
    "vram_ceiling: keep peak VRAM below target GPU budget without triggering OOM fallback",
    "algorithm_invariance: do not alter mathematical definitions, seeds, or evaluation graders",
]

_COMPLIANCE_ANOMALY_KINDS = frozenset({
    "RESUME_OR_HEARTBEAT_DISABLED",
    "FORCED_EAGER_MODE",
    "SERIAL_PREFETCH_WAIT",
    "ENGINE_BYPASSED",
    "CELERIS_PARITY_FAILED",
    "CELERIS_RUNTIME_ALERT",
    "CELERIS_GRAPH_DOWNGRADED",
    "SLOW_KERNEL_FALLBACK",
})


class PerfTicketDict(TypedDict):
    id: str
    priority: Literal["P0", "P1", "P2"]
    code: str
    job: str
    impact_pct: float | None
    est_s: float
    source_refs: list[str]
    summary: str
    evidence: dict[str, Any]
    suggested_action: str
    guardrails: list[str]


class PerfTicketReportDict(TypedDict):
    schema_ver: Literal[1]
    created_at: str
    log_dir: str
    verdict: Literal["CLEAN", "OPTIMIZE_RECOMMENDED", "OPTIMIZE_URGENT"]
    n_tickets: int
    n_p0: int
    n_p1: int
    tickets: list[PerfTicketDict]


TicketRule = Callable[[dict[str, Any]], list[dict[str, Any]]]


def validate_perf_ticket_report(payload: dict[str, Any]) -> None:
    """Validate `perf_ticket.json` (`schema_ver = 1`) against the typed AutoPerf contract."""
    if int(payload.get("schema_ver", 0)) != 1:
        raise ValueError(f"Unsupported perf_ticket schema_ver={payload.get('schema_ver')!r}; expected 1")
    verdict = payload.get("verdict")
    if verdict not in ("CLEAN", "OPTIMIZE_RECOMMENDED", "OPTIMIZE_URGENT"):
        raise ValueError(f"Invalid perf_ticket verdict={verdict!r}")
    tickets = payload.get("tickets")
    if not isinstance(tickets, list):
        raise ValueError("perf_ticket 'tickets' must be a list")
    if int(payload.get("n_tickets", -1)) != len(tickets):
        raise ValueError(f"n_tickets={payload.get('n_tickets')!r} != len(tickets)={len(tickets)}")
    exp_p0 = sum(1 for t in tickets if isinstance(t, dict) and t.get("priority") == "P0")
    exp_p1 = sum(1 for t in tickets if isinstance(t, dict) and t.get("priority") == "P1")
    if int(payload.get("n_p0", -1)) != exp_p0 or int(payload.get("n_p1", -1)) != exp_p1:
        raise ValueError("n_p0 / n_p1 mismatch against tickets list")
    req_keys = ("id", "priority", "code", "job", "est_s", "source_refs", "summary", "evidence", "suggested_action", "guardrails")
    for idx, t in enumerate(tickets):
        if not isinstance(t, dict):
            raise ValueError(f"ticket[{idx}] must be a dict")
        missing = [k for k in req_keys if k not in t]
        if missing:
            raise ValueError(f"ticket[{idx}] missing required keys: {missing}")
        if t["priority"] not in ("P0", "P1", "P2"):
            raise ValueError(f"ticket[{idx}] invalid priority={t['priority']!r}")
        if not isinstance(t["source_refs"], list) or not isinstance(t["guardrails"], list):
            raise ValueError(f"ticket[{idx}] source_refs and guardrails must be lists")


def _default_suggested_action(kind: str, an: dict[str, Any]) -> str:
    if kind == "SLOW_KERNEL_FALLBACK":
        pkgs = an.get("missing_packages") or []
        pkg_s = " ".join(str(p) for p in pkgs) if pkgs else "flash-linear-attention causal-conv1d"
        return (
            f"Install optimized CUDA/Triton kernels (`pip install {pkg_s}`) to eliminate 5x-10x "
            "PyTorch reference fallback slowdown and VRAM blowup."
        )
    actions = {
        "CELERIS_PARITY_FAILED": (
            "Investigate Celeris numerical parity failure immediately before trusting any benchmark scores; "
            "re-run local HF vs Celeris parity gate with identical dtype/kernel stack."
        ),
        "CELERIS_RUNTIME_ALERT": (
            "Inspect `metrics.celeris.alerts` in the profile JSON and resolve the flagged engine/cache/graph alert."
        ),
        "CUSOLVER_LINALG_STALL": (
            "Replace GPU small-batch `torch.linalg.svd`/`svdvals`/`eigh`/`eigvalsh` calls with "
            "`velarun.worker.linalg.batched_gram_svdvals` or `batched_top_r_left_singular` "
            "(GPU Gram + CPU LAPACK, ~16x faster & zero cuSOLVER workspace OOM)."
        ),
        "CUDA_HOST_SYNC": (
            "Remove per-step `.item()`/`.tolist()`/`.cpu()`/`.numpy()`/`cuda.synchronize()` calls from inner GPU loops; "
            "accumulate tensors on GPU and transfer once at batch/wave boundaries."
        ),
        "ENGINE_BYPASSED": (
            "Route batch generation through `Celeris` / `ContinuousBatchDecoder` instead of raw `model.generate(...)` or static batch loops."
        ),
        "RESUME_OR_HEARTBEAT_DISABLED": (
            "Keep `item_resume=True` and `partial_heartbeat=True` enabled by default unless the user explicitly approved disabling them."
        ),
        "FORCED_EAGER_MODE": (
            "Remove hardcoded `perf_mode='eager'` and let Celeris auto-negotiate `full`/`piecewise` (or document `# celeris-allow: <reason>`)."
        ),
        "SERIAL_PREFETCH_WAIT": (
            "Register upcoming models & datasets in `AsyncAssetPool` (`pool.plan(...)`) so I/O and preprocessing fold behind previous GPU compute."
        ),
        "GPU_UNDERUTILIZED": (
            "Increase batch size / enable ContinuousBatchDecoder + PagedRadixBackend + AsyncPrefillPipeline to saturate GPU compute/bandwidth."
        ),
        "VRAM_HEADROOM_UNDERUSED": (
            "Increase batch size / enable ContinuousBatchDecoder + PagedRadixBackend + AsyncPrefillPipeline to saturate GPU compute/bandwidth."
        ),
        "OOM_THRASHING": (
            "Switch variable-length evaluation from fixed item batch size B to token-budget batching (Celeris TokenBudgetBatcher) or tighten hot_ctrl ceiling."
        ),
        "CELERIS_GRAPH_DOWNGRADED": (
            "Inspect Celeris downgrade reason (hook/mask/shape mismatch) and resolve dynamic control flow or capture boundary."
        ),
    }
    return actions.get(
        kind,
        "Inspect hotspot function/phase; remove redundant host syncs, copies, or Python loops without changing math.",
    )


def build_perf_tickets(
    probe_payload: dict[str, Any],
    *,
    extra_rules: Sequence[TicketRule] | None = None,
    dedup_anomalies: bool = False,
) -> PerfTicketReportDict:
    """Derive deterministic, machine-readable optimization tickets from a run's `perf_probe.json`."""
    tickets: list[dict[str, Any]] = []
    jobs = list(probe_payload.get("jobs") or [])

    for j in jobs:
        job = str(j.get("job") or "unknown")
        is_gpu = bool(j.get("is_gpu", True))
        elapsed_s = float(j.get("elapsed_s", 0.0))
        samples = int(j.get("samples", 0))
        has_compliance_anomaly = any(
            str(an.get("kind") or "") in _COMPLIANCE_ANOMALY_KINDS
            for an in (j.get("anomalies") or ())
        )
        if (not has_compliance_anomaly) and (
            not is_gpu
            or elapsed_s < ANOMALY_THRESHOLDS["min_elapsed_s"]
            or samples < int(ANOMALY_THRESHOLDS["min_samples"])
        ):
            continue

        if extra_rules:
            for rule in extra_rules:
                try:
                    for t in rule(j) or ():
                        tickets.append(dict(t))
                except Exception:
                    pass

        existing_codes = {t["code"] for t in tickets if t.get("job") == job} if dedup_anomalies else set()
        buckets = j.get("buckets_pct") or {}
        torch_pct = float(buckets.get("torch_ops", 0.0))
        gpu_tel_j = j.get("gpu_telemetry")
        gpu_mean_j: float | None = None
        if isinstance(gpu_tel_j, dict):
            gu_j = gpu_tel_j.get("gpu_util_pct")
            if isinstance(gu_j, dict) and gu_j.get("mean") is not None:
                gpu_mean_j = float(gu_j["mean"])

        for an in j.get("anomalies") or []:
            sev = str(an.get("severity") or "").upper()
            if sev == "INFO":
                continue
            kind = str(an.get("kind") or "ANOMALY")
            an_target = str(an.get("target") or "")
            if kind == "CUDA_HOST_SYNC" and _is_healthy_gpu_async_wait(gpu_mean_j, an_target):
                continue
            if kind == "PYTHON_CPU_BOTTLENECK" and _is_healthy_gpu_for_python_overhead(gpu_mean_j, an_target):
                continue
            if (
                kind == "DOMINANT_HOTSPOT"
                and gpu_mean_j is not None
                and gpu_mean_j >= ANOMALY_THRESHOLDS["saturated_gpu_util_pct"]
                and _is_coalesced_sync_boundary(an_target)
            ):
                continue
            if dedup_anomalies and kind in existing_codes:
                continue
            via_an = str(an.get("via") or "")
            if kind in ("SLOW_KERNEL_FALLBACK", "ENGINE_BYPASSED", "CELERIS_PARITY_FAILED"):
                prio: Literal["P0", "P1", "P2"] = "P0"
            elif kind == "DOMINANT_HOTSPOT" and via_an == "torch_ops" and torch_pct >= 95.0 and sev != "HIGH":
                prio = "P2"
            elif (
                kind
                in (
                    "DOMINANT_HOTSPOT",
                    "PYTHON_CPU_BOTTLENECK",
                    "CUSOLVER_LINALG_STALL",
                    "CUDA_HOST_SYNC",
                    "CELERIS_RUNTIME_ALERT",
                    "GPU_UNDERUTILIZED",
                    "OOM_THRASHING",
                    "RESUME_OR_HEARTBEAT_DISABLED",
                    "FORCED_EAGER_MODE",
                    "SERIAL_PREFETCH_WAIT",
                )
                or sev == "HIGH"
            ):
                prio = "P1"
            else:
                prio = "P2"
            target = str(an.get("target") or "unknown")
            tickets.append({
                "id": f"{job}:{kind}",
                "priority": prio,
                "code": kind,
                "job": job,
                "impact_pct": float(an.get("pct", 0.0)) if an.get("pct") is not None else None,
                "est_s": float(an.get("est_s", round(elapsed_s, 1))),
                "source_refs": [target] if target else [],
                "summary": str(an.get("summary") or kind),
                "evidence": dict(an),
                "suggested_action": str(an.get("suggested_action") or _default_suggested_action(kind, an)),
                "guardrails": list(_DEFAULT_GUARDRAILS),
            })

        # Single-source GPU_UNDERUTILIZED check (when build_perf_tickets is invoked directly on raw probe_payload)
        job_ticket_codes = {t["code"] for t in tickets if t.get("job") == job}
        if "GPU_UNDERUTILIZED" not in job_ticket_codes:
            under_an = detect_gpu_underutilized_anomaly(
                is_gpu=is_gpu,
                elapsed_s=elapsed_s,
                gpu_tel=gpu_tel_j if isinstance(gpu_tel_j, dict) else None,
                buckets_pct=buckets,
                top_funcs=j.get("top_funcs") or [],
                existing_anomalies=j.get("anomalies") or [],
                job_name=job,
                include_vram_headroom=False,
            )
            if under_an is not None:
                target = str(under_an.get("target") or job)
                tickets.append({
                    "id": f"{job}:GPU_UNDERUTILIZED",
                    "priority": "P1",
                    "code": "GPU_UNDERUTILIZED",
                    "job": job,
                    "impact_pct": float(under_an["pct"]),
                    "est_s": float(under_an["est_s"]),
                    "source_refs": [target] if target else [],
                    "summary": str(under_an["summary"]),
                    "evidence": {
                        "kind": "GPU_UNDERUTILIZED",
                        "gpu_util_mean_pct": under_an["gpu_util_mean_pct"],
                        "mem_bw_mean_pct": under_an["mem_bw_mean_pct"],
                        "vram_max_gb": under_an["vram_max_gb"],
                        "vram_total_gb": under_an["vram_total_gb"],
                    },
                    "suggested_action": (
                        "Eliminate serial B=1 prefill fallbacks / graph recaptures or increase batch size "
                        "(Celeris ContinuousBatchDecoder + batched prefill + CUDA Graph reuse) to saturate GPU."
                    ),
                    "guardrails": list(_DEFAULT_GUARDRAILS),
                })

    prio_rank = {"P0": 0, "P1": 1, "P2": 2}
    tickets.sort(key=lambda t: (prio_rank.get(str(t["priority"]), 9), -float(t.get("est_s") or 0.0)))
    n_p0 = sum(1 for t in tickets if t["priority"] == "P0")
    n_p1 = sum(1 for t in tickets if t["priority"] == "P1")
    verdict: Literal["CLEAN", "OPTIMIZE_RECOMMENDED", "OPTIMIZE_URGENT"] = (
        "OPTIMIZE_URGENT" if n_p0 > 0 else ("OPTIMIZE_RECOMMENDED" if n_p1 > 0 else "CLEAN")
    )
    report: PerfTicketReportDict = {
        "schema_ver": 1,
        "created_at": str(probe_payload.get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")),
        "log_dir": str(probe_payload.get("log_dir") or ""),
        "verdict": verdict,
        "n_tickets": len(tickets),
        "n_p0": n_p0,
        "n_p1": n_p1,
        "tickets": tickets,  # type: ignore[typeddict-item]
    }
    validate_perf_ticket_report(report)
    return report


def render_perf_ticket_md(ticket_payload: dict[str, Any]) -> str:
    """Render `perf_ticket.json` into a compact Markdown report."""
    lines = [
        "# AutoPerf Optimization Tickets",
        "",
        f"- Generated: `{ticket_payload.get('created_at', '')}`",
        f"- Verdict: **`{ticket_payload.get('verdict', 'CLEAN')}`** | Tickets: `{ticket_payload.get('n_tickets', 0)}` (P0=`{ticket_payload.get('n_p0', 0)}`, P1=`{ticket_payload.get('n_p1', 0)}`)",
        "",
    ]
    tickets = list(ticket_payload.get("tickets") or [])
    if not tickets:
        lines.append("No actionable performance regressions or optimization tickets detected.")
        return "\n".join(lines) + "\n"

    lines.append("| Priority | Code | Job | Impact | Est. Time | Source | Summary |")
    lines.append("|---|---|---|---:|---:|---|---|")
    for t in tickets:
        imp = f"{t['impact_pct']:.1f}%" if t.get("impact_pct") is not None else "-"
        est_s = float(t.get("est_s") or 0.0)
        est_str = f"{est_s / 60.0:.1f}m" if est_s >= 60.0 else f"{est_s:.0f}s"
        src = ", ".join(f"`{_short_func_label(r)}`" for r in (t.get("source_refs") or [])[:2]) or "-"
        lines.append(
            f"| **{t['priority']}** | `{t['code']}` | `{t['job']}` | {imp} | {est_str} | {src} | {t['summary']} |"
        )
    lines.append("")
    lines.append("## Recommended Actions")
    lines.append("")
    for t in tickets:
        lines.append(f"- **[{t['priority']}] `{t['id']}`**: {t['suggested_action']}")
    return "\n".join(lines).rstrip() + "\n"


def _load_job_gpu_telemetry(log_dir: str, job: str, *, n_jobs_in_dir: int = 1) -> dict[str, Any] | None:
    """Load sibling `{job}_gpu_telemetry_summary.json` (or `gpu_telemetry_summary.json` if single-job dir)."""
    cands = [os.path.join(log_dir, f"{job}_gpu_telemetry_summary.json")]
    if n_jobs_in_dir == 1:
        cands.append(os.path.join(log_dir, "gpu_telemetry_summary.json"))
    for path in cands:
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    doc = json.load(fh)
                if isinstance(doc, dict) and ("gpu_util_pct" in doc or "vram_used_gb" in doc):
                    return doc
            except (OSError, ValueError):
                continue
    return None


def summarize_run_profiles(
    log_dir: str,
    *,
    results_dir: str | None = None,
    extra_rules: Sequence[TicketRule] | None = None,
) -> dict[str, Any]:
    """Aggregate all `*.prof.json`, sibling GPU telemetry summaries, and `[step-hb]` timelines in `log_dir`."""
    prof_files = sorted(glob.glob(os.path.join(log_dir, "*.prof.json")))
    jobs_summary: list[dict[str, Any]] = []
    all_anomalies: list[dict[str, Any]] = []

    for pf in prof_files:
        try:
            with open(pf, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        job = str(data.get("job") or Path(pf).name.replace(".prof.json", ""))
        log_path = os.path.join(log_dir, f"{job}.log")
        phases = parse_step_hb_phases(log_path)
        anomalies = list(data.get("anomalies") or [])
        elapsed_s = float(data.get("elapsed_s", 0.0))
        if elapsed_s > 0.0 and phases:
            for ph in phases:
                if float(ph.get("est_phase_s") or 0.0) > elapsed_s:
                    ph["est_phase_s"] = round(elapsed_s, 1)
        is_gpu = bool(data.get("is_gpu", True))
        gpu_tel = (
            (_load_job_gpu_telemetry(log_dir, job, n_jobs_in_dir=len(prof_files)) or data.get("gpu_telemetry"))
            if is_gpu
            else None
        )
        log_sigs = scan_job_log_signals(log_path)
        buckets_pct = data.get("buckets_pct") or {}
        torch_pct = float(buckets_pct.get("torch_ops", 0.0))

        # 1. Slow reference kernel fallback scanner (log + Celeris introspection metrics)
        cel_metrics = (data.get("metrics") or {}).get("celeris")
        missing_pkgs = list(log_sigs.get("missing_fast_kernels") or ())
        if isinstance(cel_metrics, dict):
            for pkg in cel_metrics.get("missing_fast_kernels") or ():
                if str(pkg) not in missing_pkgs:
                    missing_pkgs.append(str(pkg))
        if missing_pkgs or int(log_sigs.get("ref_fallback_lines") or 0) > 0:
            pkg_label = ", ".join(missing_pkgs) if missing_pkgs else "optimized CUDA kernels"
            anomalies.append({
                "kind": "SLOW_KERNEL_FALLBACK",
                "severity": "HIGH",
                "target": pkg_label,
                "pct": None,
                "est_s": round(elapsed_s, 1),
                "missing_packages": missing_pkgs,
                "ref_fallback_lines": int(log_sigs.get("ref_fallback_lines") or 0),
                "summary": f"Model fell back to slow reference PyTorch kernels (missing: {pkg_label})",
            })

        sched_oom_cnt = 0
        if gpu_tel is not None:
            gpu_u = gpu_tel.get("gpu_util_pct") or {}
            vram_u = gpu_tel.get("vram_used_gb") or {}
            vram_tot = float(gpu_tel.get("vram_total_gb") or 0.0)
            gpu_mean = float(gpu_u.get("mean", 100.0)) if gpu_u else 100.0
            vram_max = float(vram_u.get("max", vram_tot)) if vram_u else vram_tot
            vram_frac = (vram_max / vram_tot) if vram_tot > 0 else 1.0

            if (gpu_u and gpu_mean >= ANOMALY_THRESHOLDS["saturated_gpu_util_pct"]) or (
                vram_tot > 0 and vram_frac >= ANOMALY_THRESHOLDS["saturated_vram_frac"]
            ):
                for an in anomalies:
                    if an.get("kind") == "DOMINANT_HOTSPOT" and (
                        an.get("via") == "torch_ops" or "via torch_ops" in str(an.get("summary") or "")
                    ):
                        an["severity"] = "INFO"

            if gpu_u:
                for an in anomalies:
                    an_kind = an.get("kind")
                    an_target = str(an.get("target") or "")
                    if an_kind == "CUDA_HOST_SYNC" and _is_healthy_gpu_async_wait(gpu_mean, an_target):
                        an["severity"] = "INFO"
                    elif an_kind == "PYTHON_CPU_BOTTLENECK" and _is_healthy_gpu_for_python_overhead(gpu_mean, an_target):
                        an["severity"] = "INFO"
                    elif (
                        an_kind == "DOMINANT_HOTSPOT"
                        and gpu_mean >= ANOMALY_THRESHOLDS["saturated_gpu_util_pct"]
                        and _is_coalesced_sync_boundary(an_target)
                    ):
                        an["severity"] = "INFO"

            hw_an = detect_gpu_underutilized_anomaly(
                is_gpu=is_gpu,
                elapsed_s=elapsed_s,
                gpu_tel=gpu_tel,
                buckets_pct=buckets_pct,
                top_funcs=data.get("top_funcs") or [],
                existing_anomalies=anomalies,
                job_name=job,
                include_vram_headroom=True,
            )
            if hw_an is not None:
                anomalies.append(hw_an)

            sched_tel = gpu_tel.get("scheduler")
            if isinstance(sched_tel, dict):
                sched_oom_cnt = int(sched_tel.get("oom_count") or 0)

        tot_oom_cnt = max(sched_oom_cnt, int(log_sigs.get("log_oom_events") or 0))
        if is_gpu and tot_oom_cnt >= int(ANOMALY_THRESHOLDS["oom_thrashing_min_count"]):
            anomalies.append({
                "kind": "OOM_THRASHING",
                "severity": "HIGH",
                "target": job,
                "pct": None,
                "est_s": round(elapsed_s, 1),
                "oom_count": tot_oom_cnt,
                "summary": f"Repeated in-flight CUDA OOM thrashing: {tot_oom_cnt} OOMs during {elapsed_s / 60.0:.1f}m",
            })

        if isinstance(cel_metrics, dict):
            req_m = str(cel_metrics.get("requested_mode") or "").lower()
            act_m = str(cel_metrics.get("active_mode") or "").lower()
            eager_s = int(cel_metrics.get("eager_steps") or 0)
            dgs = [d for d in (cel_metrics.get("downgrades") or ()) if str(d).strip()]
            if dgs or (req_m in ("full", "piecewise") and eager_s >= 10):
                why = str(dgs[0]) if dgs else f"{req_m}->{act_m or 'eager'}"
                anomalies.append({
                    "kind": "CELERIS_GRAPH_DOWNGRADED",
                    "severity": "WARN",
                    "target": "celeris:StepExecutor",
                    "pct": None,
                    "est_s": round(elapsed_s, 1),
                    "downgrades": dgs[:16],
                    "eager_steps": eager_s,
                    "summary": f"Celeris downgraded {req_m or '?'} -> {act_m or 'eager'} ({why}; {eager_s} eager steps)",
                })
            elif req_m == "eager" and eager_s >= 10:
                anomalies.append({
                    "kind": "FORCED_EAGER_MODE",
                    "severity": "WARN",
                    "target": "celeris:DecodeConfig",
                    "pct": None,
                    "est_s": round(elapsed_s, 1),
                    "summary": f"Caller forced `perf_mode='eager'` ({eager_s} steps); verify if downgrade was intentional",
                })

            p_fail = int(cel_metrics.get("parity_checks_failed") or 0)
            if p_fail > 0:
                anomalies.append({
                    "kind": "CELERIS_PARITY_FAILED",
                    "severity": "HIGH",
                    "target": "celeris:ParityCheck",
                    "pct": None,
                    "est_s": round(elapsed_s, 1),
                    "parity_checks_failed": p_fail,
                    "parity_checks_passed": int(cel_metrics.get("parity_checks_passed") or 0),
                    "summary": f"Celeris numerical parity check FAILED ({p_fail} failure(s)) — outputs may diverge from HF reference!",
                })

            cel_alerts = [str(a).strip() for a in (cel_metrics.get("alerts") or ()) if str(a).strip()]
            if cel_alerts:
                anomalies.append({
                    "kind": "CELERIS_RUNTIME_ALERT",
                    "severity": "WARN",
                    "target": "celeris:Runtime",
                    "pct": None,
                    "est_s": round(elapsed_s, 1),
                    "alerts": cel_alerts[:16],
                    "summary": f"Celeris emitted {len(cel_alerts)} runtime alert(s): {cel_alerts[0][:160]}",
                })

        metrics_dict = data.get("metrics") or {}
        res_m = metrics_dict.get("resume")
        if isinstance(res_m, dict):
            ir_on = bool(res_m.get("item_resume", True))
            hb_on = bool(res_m.get("partial_heartbeat", True))
            if (not ir_on) or (not hb_on):
                off_bits = []
                if not ir_on:
                    off_bits.append("item_resume=False")
                if not hb_on:
                    off_bits.append("partial_heartbeat=False")
                why_r = str(res_m.get("disable_reason") or "unspecified")
                anomalies.append({
                    "kind": "RESUME_OR_HEARTBEAT_DISABLED",
                    "severity": "WARN",
                    "target": "velarun:run_resumable_eval",
                    "pct": None,
                    "est_s": round(elapsed_s, 1),
                    "summary": f"Resume/heartbeat disabled ({', '.join(off_bits)}; reason={why_r})",
                })

        pf_m = metrics_dict.get("prefetch")
        if isinstance(pf_m, dict):
            w_s = float(pf_m.get("total_wait_s") or 0.0)
            f_s = float(pf_m.get("total_folded_s") or 0.0)
            if w_s >= 30.0 and f_s < w_s * 0.25:
                anomalies.append({
                    "kind": "SERIAL_PREFETCH_WAIT",
                    "severity": "WARN",
                    "target": "velarun:AsyncAssetPool",
                    "pct": round(100.0 * w_s / max(1.0, elapsed_s), 1),
                    "est_s": round(w_s, 1),
                    "summary": f"Serial prefetch wait={w_s:.1f}s vs folded={f_s:.1f}s (model/dataset prep not overlapped)",
                })

        compliance = {
            "celeris": (
                f"ACTIVE({cel_metrics.get('active_mode', '?')}, sdpa={'math_fallback' if cel_metrics.get('math_sdpa_fallback') else 'fused'})"
                if isinstance(cel_metrics, dict)
                else "UNREPORTED"
            ),
            "resume": (
                f"ITEM_PARTIAL(hb={'ON' if res_m.get('partial_heartbeat', True) else 'OFF'})"
                if isinstance(res_m, dict) and res_m.get("item_resume", True)
                else ("DISABLED" if isinstance(res_m, dict) else "UNREPORTED")
            ),
            "prefetch": (
                f"OVERLAPPED(folded={pf_m.get('total_folded_s', 0)}s, wait={pf_m.get('total_wait_s', 0)}s)"
                if isinstance(pf_m, dict) and pf_m.get("overlapped")
                else ("SERIAL" if isinstance(pf_m, dict) else "UNREPORTED")
            ),
        }

        phase_total_s = sum(float(p["est_phase_s"]) for p in phases)
        if phase_total_s >= ANOMALY_THRESHOLDS["slow_phase_min_total_s"] and len(phases) >= 2:
            slowest = max(phases, key=lambda x: float(x["est_phase_s"]))
            share = 100.0 * float(slowest["est_phase_s"]) / phase_total_s
            phase_thresh = (
                ANOMALY_THRESHOLDS["slow_phase_gpu_torch_share_pct"]
                if (is_gpu and torch_pct >= 95.0)
                else ANOMALY_THRESHOLDS["slow_phase_default_share_pct"]
            )
            if share >= phase_thresh and float(slowest["est_phase_s"]) >= ANOMALY_THRESHOLDS["slow_phase_min_est_s"]:
                anomalies.append({
                    "kind": "SLOW_PHASE_DOMINANCE",
                    "severity": "WARN",
                    "target": slowest["phase"],
                    "pct": round(share, 1),
                    "est_s": slowest["est_phase_s"],
                    "summary": f"Phase `{slowest['phase']}` accounts for {share:.0f}% (~{slowest['est_phase_s'] / 60.0:.1f}m, spd={slowest['spd_last']:.2f}s/item)",
                })

        for an in anomalies:
            all_anomalies.append({"job": job, **an})

        jobs_summary.append({
            "job": job,
            "is_gpu": bool(data.get("is_gpu", True)),
            "elapsed_s": float(data.get("elapsed_s", 0.0)),
            "samples": int(data.get("samples", 0)),
            "buckets_pct": data.get("buckets_pct") or {},
            "top_funcs": (data.get("top_funcs") or [])[:6],
            "counters": data.get("counters") or {},
            "metrics": data.get("metrics") or {},
            "segments": data.get("segments") or [],
            "phases": phases,
            "gpu_telemetry": gpu_tel,
            "compliance": compliance,
            "anomalies": anomalies,
            "compact_line": str(data.get("compact_line") or ""),
        })

    jobs_summary.sort(key=lambda x: -float(x["elapsed_s"]))
    payload = {
        "schema_ver": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "log_dir": str(log_dir),
        "n_jobs": len(jobs_summary),
        "n_anomalies": len(all_anomalies),
        "anomalies": all_anomalies,
        "jobs": jobs_summary,
    }
    ticket_payload = build_perf_tickets(payload, extra_rules=extra_rules)
    payload["ticket_verdict"] = ticket_payload["verdict"]
    payload["n_tickets"] = ticket_payload["n_tickets"]

    lines = [
        "# AutoPerf Probe Summary",
        "",
        f"- Generated: `{payload['created_at']}`",
        f"- Jobs profiled: `{len(jobs_summary)}` | Anomalies: `{len(all_anomalies)}` | Verdict: `{ticket_payload['verdict']}` (`{ticket_payload['n_tickets']}` tickets)",
        "",
    ]
    if jobs_summary:
        lines.append("## Runtime Compliance Stamp")
        lines.append("")
        for j in jobs_summary:
            c = j.get("compliance") or {}
            lines.append(
                f"- `{j['job']}`: celeris=`{c.get('celeris', 'UNREPORTED')}` | "
                f"resume=`{c.get('resume', 'UNREPORTED')}` | prefetch=`{c.get('prefetch', 'UNREPORTED')}`"
            )
        lines.append("")
    if all_anomalies:
        lines.append("## Flagged Anomalies")
        lines.append("")
        for an in all_anomalies:
            lines.append(f"- **[{an['severity']}] `{an['job']}` ({an['kind']})**: {an['summary']}")
        lines.append("")
    if jobs_summary:
        lines.append("## Job Overview")
        lines.append("")
        lines.append("| Job | Type | Elapsed | Samples | Top Hotspot | Buckets (torch/py/np/io) | Anomalies |")
        lines.append("|---|---|---:|---:|---|---|---:|")
        for j in jobs_summary:
            b = j["buckets_pct"]
            b_str = f"{b.get('torch_ops', 0):.0f}% / {b.get('pure_python', 0):.0f}% / {b.get('numpy_cpu', 0):.0f}% / {b.get('io_wait', 0):.0f}%"
            top0 = j["top_funcs"][0] if j["top_funcs"] else None
            top_str = f"`{_short_func_label(top0['hot_line'])}` ({top0['self_pct']:.0f}%)" if top0 else "-"
            jtype = "GPU" if j["is_gpu"] else "CPU"
            el_m = j["elapsed_s"] / 60.0
            el_str = f"{el_m:.1f}m" if el_m >= 1.0 else f"{j['elapsed_s']:.1f}s"
            lines.append(f"| `{j['job']}` | {jtype} | {el_str} | {j['samples']} | {top_str} | {b_str} | {len(j['anomalies'])} |")
        lines.append("")
        lines.append("## Per-Job Top Hotspots & Phases")
        lines.append("")
        for j in jobs_summary:
            lines.append(f"### `{j['job']}` ({j['elapsed_s']:.1f}s, {j['samples']} samples)")
            for tf in j["top_funcs"]:
                via = f" via `{_short_func_label(tf['via'])}`" if tf.get("via") else ""
                lines.append(
                    f"- `{_short_func_label(tf['hot_line'])}`: "
                    f"self={tf.get('self_pct', 0):.1f}%, incl={tf.get('incl_pct', 0):.1f}%{via}"
                )
            if j["counters"] or j["metrics"]:
                kv_items = [f"{k}={v}" for k, v in sorted((j["counters"] or {}).items())] + [
                    f"{k}={v}" for k, v in sorted((j["metrics"] or {}).items())
                ]
                lines.append(f"- telemetry: {', '.join(kv_items[:12])}")
            hw = j.get("gpu_telemetry")
            if isinstance(hw, dict):
                gu = hw.get("gpu_util_pct") or {}
                mu = hw.get("mem_util_pct") or {}
                vu = hw.get("vram_used_gb") or {}
                vt = float(hw.get("vram_total_gb") or 0.0)
                lines.append(
                    f"- gpu_hw: util={float(gu.get('mean', 0.0)):.1f}% (p95={float(gu.get('p95', 0.0)):.0f}%), "
                    f"mem_bw={float(mu.get('mean', 0.0)):.1f}%, "
                    f"vram={float(vu.get('mean', 0.0)):.1f}/{vt:.1f}GB (max={float(vu.get('max', 0.0)):.1f}GB)"
                )
            for ph in j["phases"]:
                lines.append(
                    f"- phase `{ph['phase']}`: done={ph.get('done', ph.get('done_last', 0))}/{ph.get('total', 0)}, "
                    f"spd={ph.get('spd_last', 0):.2f}s/item, est={ph.get('est_phase_s', 0) / 60.0:.1f}m"
                )
            lines.append("")

    md_text = "\n".join(lines).rstrip() + "\n"
    ticket_md = render_perf_ticket_md(ticket_payload)
    _atomic_write_json(os.path.join(log_dir, "perf_probe.json"), payload)
    _atomic_write_text(os.path.join(log_dir, "perf_probe.md"), md_text)
    _atomic_write_json(os.path.join(log_dir, "perf_ticket.json"), ticket_payload)
    _atomic_write_text(os.path.join(log_dir, "perf_ticket.md"), ticket_md)
    if results_dir and os.path.isdir(results_dir):
        _atomic_write_json(os.path.join(results_dir, "perf_probe.json"), payload)
        _atomic_write_text(os.path.join(results_dir, "perf_probe.md"), md_text)
        _atomic_write_json(os.path.join(results_dir, "perf_ticket.json"), ticket_payload)
        _atomic_write_text(os.path.join(results_dir, "perf_ticket.md"), ticket_md)
    return payload


def summarize_chain_perf_tickets(
    chain_run_dir: str | Path,
    step_run_dirs: list[tuple[str, str | Path]],
    *,
    step_key: str = "step",
) -> dict[str, Any]:
    """Aggregate per-step `perf_ticket.json` files into a single chain-level bundle."""
    all_tickets: list[dict[str, Any]] = []
    step_summaries: list[dict[str, Any]] = []
    skey = str(step_key or "step")
    for step_name, sdir in step_run_dirs:
        tp = Path(sdir) / "perf_ticket.json"
        if not tp.is_file():
            continue
        try:
            doc = json.loads(tp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        step_entry = {
            skey: str(step_name),
            "run_dir": str(sdir),
            "verdict": str(doc.get("verdict") or "CLEAN"),
            "n_tickets": int(doc.get("n_tickets") or 0),
            "n_p0": int(doc.get("n_p0") or 0),
            "n_p1": int(doc.get("n_p1") or 0),
        }
        if skey != "step":
            step_entry["step"] = str(step_name)
        step_summaries.append(step_entry)
        for t in doc.get("tickets") or []:
            t_entry = {skey: str(step_name), **t}
            if skey != "step":
                t_entry["step"] = str(step_name)
            all_tickets.append(t_entry)

    prio_rank = {"P0": 0, "P1": 1, "P2": 2}
    all_tickets.sort(key=lambda t: (prio_rank.get(str(t.get("priority")), 9), -float(t.get("est_s") or 0.0)))
    n_p0 = sum(1 for t in all_tickets if t.get("priority") == "P0")
    n_p1 = sum(1 for t in all_tickets if t.get("priority") == "P1")
    verdict = "OPTIMIZE_URGENT" if n_p0 > 0 else ("OPTIMIZE_RECOMMENDED" if n_p1 > 0 else "CLEAN")
    payload = {
        "schema_ver": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verdict": verdict,
        "n_steps": len(step_summaries),
        "n_tickets": len(all_tickets),
        "n_p0": n_p0,
        "n_p1": n_p1,
        "steps": step_summaries,
        "tickets": all_tickets,
    }
    cdir = Path(chain_run_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(str(cdir / "chain_perf_tickets.json"), payload)
    _atomic_write_text(str(cdir / "chain_perf_tickets.md"), render_perf_ticket_md(payload))
    return payload


__all__ = [
    "PerfTicketDict",
    "PerfTicketReportDict",
    "TicketRule",
    "_load_job_gpu_telemetry",
    "build_perf_tickets",
    "render_perf_ticket_md",
    "summarize_chain_perf_tickets",
    "summarize_run_profiles",
    "validate_perf_ticket_report",
]
