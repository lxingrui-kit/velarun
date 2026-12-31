#!/usr/bin/env python3
"""Zero-touch lightweight statistical performance probe facade (`velarun.profiler.autoprof` / `vr-prof`).

Re-exports all public APIs from:
  - `velarun.profiler.sampler`: `AutoProfSampler`
  - `velarun.profiler.analyzer`: `ANOMALY_THRESHOLDS`, `detect_profile_anomalies`, `detect_gpu_underutilized_anomaly`, `parse_step_hb_phases`, `scan_job_log_signals`
  - `velarun.profiler.tickets`: `build_perf_tickets`, `render_perf_ticket_md`, `summarize_run_profiles`, `summarize_chain_perf_tickets`, `validate_perf_ticket_report`
"""
from __future__ import annotations

import argparse
import atexit
from collections import Counter
import json
import os
from pathlib import Path
import sys
from typing import Any

from velarun._primitives import env_any as _env_any
from velarun.profiler.analyzer import (
    ANOMALY_THRESHOLDS,
    _is_coalesced_sync_boundary,
    _is_healthy_gpu_async_wait,
    _is_healthy_gpu_for_python_overhead,
    _looks_startup_load,
    _short_func_label,
    detect_gpu_underutilized_anomaly,
    detect_profile_anomalies,
    parse_step_hb_phases,
    scan_job_log_signals,
)
from velarun.profiler.sampler import (
    AutoProfSampler,
    _ALL_BUCKETS,
    _classify_external_bucket,
    _classify_source_line,
    _is_ignored_internal,
    _merge_celeris_metrics,
    _norm_path,
    _pct_summary_local,
    _query_visible_gpu_telemetry,
)
from velarun.profiler.tickets import (
    PerfTicketDict,
    PerfTicketReportDict,
    TicketRule,
    _load_job_gpu_telemetry,
    build_perf_tickets,
    render_perf_ticket_md,
    summarize_chain_perf_tickets,
    summarize_run_profiles,
    validate_perf_ticket_report,
)

_ACTIVE_SAMPLER: AutoProfSampler | None = None


def _get_active_sampler() -> Any | None:
    if _ACTIVE_SAMPLER is not None:
        return _ACTIVE_SAMPLER
    rt = sys.modules.get("_vr_autoprof_runtime")
    if rt is not None:
        s = getattr(rt, "_ACTIVE_SAMPLER", None)
        if s is not None:
            return s
    return None


def record_counter(name: str, delta: int = 1) -> None:
    """Zero-CUDA-sync counter increment recorded into the active job's `*.prof.json`."""
    sampler = _get_active_sampler()
    if sampler is not None:
        try:
            sampler.inc_counter(name, delta)
        except Exception:
            pass


def record_metric(name: str, value: Any) -> None:
    """Zero-CUDA-sync scalar metadata snapshot recorded into the active job's `*.prof.json`."""
    sampler = _get_active_sampler()
    if sampler is not None:
        try:
            sampler.set_metric(name, value)
        except Exception:
            pass


def begin_segment(name: str) -> None:
    """Begin a named profiling segment (e.g. per resident task) on the active `AutoProfSampler`."""
    sampler = _get_active_sampler()
    if sampler is not None:
        try:
            sampler.begin_segment(name)
        except Exception:
            pass


def mark_startup_done(reason: str = "") -> dict[str, Any] | None:
    """Signal that job startup/model-load finished and emit the one-time `[StartupProfile]` top-K line."""
    sampler = _get_active_sampler()
    if sampler is not None:
        try:
            return sampler.mark_startup_done(reason=reason, emit=True)
        except Exception:
            pass
    return None


def install_from_env() -> AutoProfSampler | None:
    """Activate sampler once for the owning job process (skips forked/spawned worker subprocesses)."""
    global _ACTIVE_SAMPLER
    if _ACTIVE_SAMPLER is not None:
        return _ACTIVE_SAMPLER
    if _env_any("VR_AUTOPROF", default="0") != "1":
        return None
    out_path = _env_any("VR_AUTOPROF_OUT")
    if not out_path:
        return None

    pid_str = str(os.getpid())
    owner = _env_any("VR_AUTOPROF_OWNER_PID")
    if owner and owner != pid_str:
        return None
    os.environ["VR_AUTOPROF_OWNER_PID"] = pid_str

    job_name = _env_any("VR_AUTOPROF_JOB") or Path(out_path).stem
    repo_root = _env_any("VR_AUTOPROF_ROOT") or os.getcwd()
    is_gpu = _env_any("VR_AUTOPROF_IS_GPU", default="1") != "0"
    try:
        interval_ms = float(_env_any("VR_AUTOPROF_INTERVAL_MS", default="250"))
    except ValueError:
        interval_ms = 250.0
    try:
        flush_s = float(_env_any("VR_AUTOPROF_FLUSH_S", default="30"))
    except ValueError:
        flush_s = 30.0

    sampler = AutoProfSampler(
        out_path=out_path,
        job_name=job_name,
        repo_root=repo_root,
        is_gpu=is_gpu,
        interval_s=interval_ms / 1000.0,
        flush_s=flush_s,
    )
    _ACTIVE_SAMPLER = sampler
    sampler.start()
    atexit.register(sampler.stop_and_flush)
    return sampler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize AutoPerf `*.prof.json` probe logs & tickets.")
    ap.add_argument("log_dir", help="Directory containing `*.prof.json` and `*.log` files")
    ap.add_argument("--results-dir", default=None, help="Optional mirror directory for probe & ticket outputs")
    ap.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    args = ap.parse_args(argv)
    payload = summarize_run_profiles(args.log_dir, results_dir=args.results_dir)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[vr-prof] jobs={payload['n_jobs']} anomalies={payload['n_anomalies']} "
            f"verdict={payload['ticket_verdict']} tickets={payload['n_tickets']}"
        )
    return 0


__all__ = [
    "ANOMALY_THRESHOLDS",
    "AutoProfSampler",
    "Counter",
    "PerfTicketDict",
    "PerfTicketReportDict",
    "TicketRule",
    "_ACTIVE_SAMPLER",
    "_ALL_BUCKETS",
    "_classify_external_bucket",
    "_classify_source_line",
    "_get_active_sampler",
    "_is_coalesced_sync_boundary",
    "_is_healthy_gpu_async_wait",
    "_is_ignored_internal",
    "_load_job_gpu_telemetry",
    "_looks_startup_load",
    "_merge_celeris_metrics",
    "_norm_path",
    "_pct_summary_local",
    "_query_visible_gpu_telemetry",
    "_short_func_label",
    "begin_segment",
    "build_perf_tickets",
    "detect_gpu_underutilized_anomaly",
    "detect_profile_anomalies",
    "install_from_env",
    "main",
    "mark_startup_done",
    "parse_step_hb_phases",
    "record_counter",
    "record_metric",
    "render_perf_ticket_md",
    "scan_job_log_signals",
    "summarize_chain_perf_tickets",
    "summarize_run_profiles",
    "validate_perf_ticket_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
