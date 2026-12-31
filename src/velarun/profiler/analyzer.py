"""Single Source of Truth for AutoPerf anomaly detection, thresholds, log scanning, and `[step-hb]` phase parsing."""
from __future__ import annotations

import os
import re
from typing import Any, Mapping, Sequence

from velarun.scheduler.budget import parse_step_hb

# Single Source of Truth for AutoPerf anomaly & GPU underutilization thresholds
ANOMALY_THRESHOLDS: dict[str, float] = {
    "min_elapsed_s": 30.0,
    "min_samples": 20.0,
    "dominant_hotspot_pct": 55.0,
    "dominant_hotspot_min_s": 60.0,
    "cusolver_pct": 20.0,
    "cusolver_min_s": 15.0,
    "cuda_host_sync_pct": 25.0,
    "cuda_host_sync_min_s": 20.0,
    "cuda_sync_healthy_coalesced_gpu_util_pct": 55.0,
    "cuda_sync_healthy_general_gpu_util_pct": 75.0,
    "python_overhead_healthy_gpu_util_pct": 55.0,
    "python_cpu_pct": 35.0,
    "python_cpu_min_s": 45.0,
    "io_wait_pct": 30.0,
    "io_wait_min_s": 45.0,
    "startup_short_job_max_s": 180.0,
    "gpu_underutilized_min_elapsed_s": 120.0,
    "gpu_underutilized_util_pct": 50.0,
    "gpu_underutilized_dl_io_pct": 40.0,
    "vram_headroom_min_elapsed_s": 180.0,
    "vram_headroom_max_frac": 0.55,
    "vram_headroom_max_gpu_util_pct": 60.0,
    "saturated_gpu_util_pct": 70.0,
    "saturated_vram_frac": 0.75,
    "oom_thrashing_min_count": 3.0,
    "slow_phase_min_total_s": 120.0,
    "slow_phase_min_est_s": 120.0,
    "slow_phase_gpu_torch_share_pct": 85.0,
    "slow_phase_default_share_pct": 70.0,
}

_STARTUP_LOAD_MARKERS: tuple[str, ...] = (
    "from_pretrained",
    "load_hf_model",
    "load_frozen_base_model",
    "load_model",
    "load_qwen",
    "load_tokenizer",
    "_load_model",
    "snapshot_download",
    "prefetch",
)

_COALESCED_SYNC_MARKERS: tuple[str, ...] = (
    "_flush_step_tokens",
    "_drain_async_token_flush",
    "_stage_async_token_flush",
    "stage_async",
    "async_flush.py",
    "batch_flush",
    "wait_stream",
    "drain_async",
)

_SLOW_KERNEL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"flash[-_]linear[-_]attention|\bfla\b.*not installed", re.IGNORECASE), "flash-linear-attention"),
    (re.compile(r"causal[-_]conv1d.*not installed|install\s+`?causal[-_]conv1d`?", re.IGNORECASE), "causal-conv1d"),
    (re.compile(r"mamba[-_]ssm.*not installed|install\s+`?mamba[-_]ssm`?|mamba_chunk_scan_combined", re.IGNORECASE), "mamba-ssm"),
    (re.compile(r"flash[-_]attn.*not installed|install\s+`?flash[-_]attn`?", re.IGNORECASE), "flash-attn"),
)
_REF_FALLBACK_RE = re.compile(
    r"falling back to its reference pytorch implementation|reference pytorch implementation because"
    r"|the fast path is not available|falling back to slow|mamba_chunk_scan_combined",
    re.IGNORECASE,
)
_LOG_OOM_ROLLBACK_RE = re.compile(
    r"CUDA OOM\s*->\s*rollback|B\d+\s*(?:→|->)\s*B\d+\s+OOM|torch\.OutOfMemoryError|"
    r"CUDA out of memory|CUDA_ERROR_OUT_OF_MEMORY|Triton Error \[(?:CUDA|HIP)\]: out of memory",
    re.IGNORECASE,
)


def _short_func_label(func_key: str) -> str:
    if ":" not in func_key:
        return func_key
    fpath, rest = func_key.split(":", 1)
    return f"{os.path.basename(fpath)}:{rest}"


def _looks_startup_load(target: str) -> bool:
    low = (target or "").lower()
    return any(tok in low for tok in _STARTUP_LOAD_MARKERS)


def _is_coalesced_sync_boundary(target: str) -> bool:
    """Return True when the sync call site is a known coalesced batch-boundary flush."""
    low = (target or "").lower()
    return any(tok in low for tok in _COALESCED_SYNC_MARKERS)


def _is_healthy_gpu_async_wait(gpu_util_pct: float | None, culprit: str) -> bool:
    """Return True when high GPU util shows CPU is merely awaiting async GPU kernels, not stalling them."""
    if gpu_util_pct is None:
        return False
    if _is_coalesced_sync_boundary(culprit):
        return float(gpu_util_pct) >= ANOMALY_THRESHOLDS["cuda_sync_healthy_coalesced_gpu_util_pct"]
    return float(gpu_util_pct) >= ANOMALY_THRESHOLDS["cuda_sync_healthy_general_gpu_util_pct"]


def _is_healthy_gpu_for_python_overhead(gpu_util_pct: float | None, culprit: str) -> bool:
    """Return True when GPU util shows the GPU is actively fed and Python frames are overlapped, not starving it."""
    if gpu_util_pct is None:
        return False
    if _is_coalesced_sync_boundary(culprit):
        return float(gpu_util_pct) >= ANOMALY_THRESHOLDS["cuda_sync_healthy_coalesced_gpu_util_pct"]
    return float(gpu_util_pct) >= ANOMALY_THRESHOLDS["python_overhead_healthy_gpu_util_pct"]


def detect_gpu_underutilized_anomaly(
    *,
    is_gpu: bool,
    elapsed_s: float,
    gpu_tel: Mapping[str, Any] | None,
    buckets_pct: Mapping[str, Any] | None,
    top_funcs: Sequence[Mapping[str, Any]] | None,
    existing_anomalies: Sequence[Mapping[str, Any]] = (),
    job_name: str = "unknown",
    include_vram_headroom: bool = True,
) -> dict[str, Any] | None:
    """Single Source of Truth for `GPU_UNDERUTILIZED` (and optional `VRAM_HEADROOM_UNDERUSED`) detection.

    Shared by both `summarize_run_profiles` and `build_perf_tickets` so thresholds never diverge.
    """
    if not is_gpu or not isinstance(gpu_tel, Mapping):
        return None
    if elapsed_s < ANOMALY_THRESHOLDS["gpu_underutilized_min_elapsed_s"]:
        return None

    gpu_u = gpu_tel.get("gpu_util_pct") or {}
    mem_u = gpu_tel.get("mem_util_pct") or {}
    vram_u = gpu_tel.get("vram_used_gb") or {}
    if not (gpu_u or vram_u):
        return None

    vram_tot = float(gpu_tel.get("vram_total_gb") or 0.0)
    has_gpu_mean = isinstance(gpu_u, Mapping) and ("mean" in gpu_u) and (gpu_u["mean"] is not None)
    gpu_mean = float(gpu_u["mean"]) if has_gpu_mean else 100.0
    mem_mean = float(mem_u.get("mean", 0.0)) if isinstance(mem_u, Mapping) and mem_u else 0.0
    vram_max = float(vram_u.get("max", vram_tot)) if isinstance(vram_u, Mapping) and vram_u else vram_tot
    vram_frac = (vram_max / vram_tot) if vram_tot > 0 else 1.0
    top0_ref = str(((list(top_funcs or []) or [{}])[0]).get("hot_line") or job_name)

    io_wait_pct = float((buckets_pct or {}).get("io_wait", 0.0))
    has_startup_an = any(str(an.get("kind") or "") == "STARTUP_LOAD_DOMINATED" for an in existing_anomalies)
    dl_dominated = io_wait_pct >= ANOMALY_THRESHOLDS["gpu_underutilized_dl_io_pct"] and _looks_startup_load(top0_ref)

    if has_gpu_mean and gpu_mean < ANOMALY_THRESHOLDS["gpu_underutilized_util_pct"] and not has_startup_an and not dl_dominated:
        return {
            "kind": "GPU_UNDERUTILIZED",
            "severity": "HIGH",
            "target": top0_ref,
            "pct": round(100.0 - gpu_mean, 1),
            "est_s": round(elapsed_s * max(0.0, 1.0 - gpu_mean / 100.0), 1),
            "gpu_util_mean_pct": round(gpu_mean, 1),
            "mem_bw_mean_pct": round(mem_mean, 1),
            "vram_max_gb": round(vram_max, 2),
            "vram_total_gb": round(vram_tot, 1),
            "summary": (
                f"GPU severely underutilized: gpu_util={gpu_mean:.1f}%, mem_bw={mem_mean:.1f}%, "
                f"vram_max={vram_max:.1f}/{vram_tot:.1f}GB ({vram_frac * 100:.0f}%) over {elapsed_s / 60.0:.1f}m"
            ),
        }

    if (
        include_vram_headroom
        and vram_tot > 0
        and vram_frac < ANOMALY_THRESHOLDS["vram_headroom_max_frac"]
        and gpu_mean < ANOMALY_THRESHOLDS["vram_headroom_max_gpu_util_pct"]
        and elapsed_s >= ANOMALY_THRESHOLDS["vram_headroom_min_elapsed_s"]
    ):
        return {
            "kind": "VRAM_HEADROOM_UNDERUSED",
            "severity": "WARN",
            "target": top0_ref,
            "pct": round((1.0 - vram_frac) * 100.0, 1),
            "est_s": round(elapsed_s * max(0.0, 0.60 - gpu_mean / 100.0), 1),
            "gpu_util_mean_pct": round(gpu_mean, 1),
            "vram_max_gb": round(vram_max, 2),
            "vram_total_gb": round(vram_tot, 1),
            "summary": (
                f"Large idle VRAM headroom: vram_max={vram_max:.1f}/{vram_tot:.1f}GB ({vram_frac * 100:.0f}%), "
                f"gpu_util={gpu_mean:.1f}% (candidate for larger batch size / continuous batching)"
            ),
        }

    return None


def detect_profile_anomalies(
    *,
    elapsed_s: float,
    samples: int,
    is_gpu: bool,
    buckets_pct: dict[str, float],
    top_funcs: list[dict[str, Any]],
    min_elapsed_s: float = ANOMALY_THRESHOLDS["min_elapsed_s"],
    min_samples: int = int(ANOMALY_THRESHOLDS["min_samples"]),
    gpu_util_mean: float | None = None,
) -> list[dict[str, Any]]:
    """Detect coarse performance outliers (dominant hotspot, cuSOLVER, CUDA sync, CPU stall, I/O stall)."""
    if elapsed_s < min_elapsed_s or samples < min_samples:
        return []
    anomalies: list[dict[str, Any]] = []

    if top_funcs:
        top0 = top_funcs[0]
        self_pct = float(top0.get("self_pct", 0.0))
        est_s = float(top0.get("est_s", 0.0))
        via = str(top0.get("via", "pure_python"))
        hot_line = str(top0.get("hot_line") or top0.get("func") or "?")
        if (
            self_pct >= ANOMALY_THRESHOLDS["dominant_hotspot_pct"]
            and est_s >= max(ANOMALY_THRESHOLDS["dominant_hotspot_min_s"], min_elapsed_s)
        ):
            saturated_coalesced = (
                is_gpu
                and gpu_util_mean is not None
                and float(gpu_util_mean) >= ANOMALY_THRESHOLDS["saturated_gpu_util_pct"]
                and _is_coalesced_sync_boundary(hot_line)
            )
            anomalies.append({
                "kind": "DOMINANT_HOTSPOT",
                "severity": "INFO" if saturated_coalesced else "WARN",
                "target": hot_line,
                "pct": round(self_pct, 1),
                "est_s": round(est_s, 1),
                "via": via,
                "summary": f"{_short_func_label(hot_line)} accounts for {self_pct:.0f}% (~{est_s / 60.0:.1f}m, via {via})",
            })

    if is_gpu:
        cusolver_pct = float(buckets_pct.get("cusolver_linalg", 0.0))
        cusolver_est_s = elapsed_s * cusolver_pct / 100.0
        if (
            cusolver_pct >= ANOMALY_THRESHOLDS["cusolver_pct"]
            and cusolver_est_s >= max(ANOMALY_THRESHOLDS["cusolver_min_s"], min_elapsed_s * 0.5)
        ):
            cusolver_cand = next(
                (f for f in top_funcs if str(f.get("via") or "") == "cusolver_linalg"),
                top_funcs[0] if top_funcs else None,
            )
            culprit = _short_func_label(str(cusolver_cand.get("hot_line") or cusolver_cand.get("func") or "unknown")) if cusolver_cand else "unknown"
            anomalies.append({
                "kind": "CUSOLVER_LINALG_STALL",
                "severity": "WARN",
                "target": culprit,
                "pct": round(cusolver_pct, 1),
                "est_s": round(cusolver_est_s, 1),
                "via": "cusolver_linalg",
                "summary": (
                    f"GPU job spent {cusolver_pct:.0f}% (~{cusolver_est_s / 60.0:.1f}m) in small-batch cuSOLVER linalg "
                    f"({culprit}); switch to `velarun.worker.linalg.batched_gram_svdvals`"
                ),
            })

        sync_pct = float(buckets_pct.get("cuda_host_sync", 0.0))
        sync_est_s = elapsed_s * sync_pct / 100.0
        if (
            sync_pct >= ANOMALY_THRESHOLDS["cuda_host_sync_pct"]
            and sync_est_s >= max(ANOMALY_THRESHOLDS["cuda_host_sync_min_s"], min_elapsed_s * 0.5)
        ):
            sync_cand = next(
                (f for f in top_funcs if str(f.get("via") or "") == "cuda_host_sync"),
                top_funcs[0] if top_funcs else None,
            )
            culprit = _short_func_label(str(sync_cand.get("hot_line") or sync_cand.get("func") or "unknown")) if sync_cand else "unknown"
            healthy_async_wait = _is_healthy_gpu_async_wait(gpu_util_mean, culprit)
            anomalies.append({
                "kind": "CUDA_HOST_SYNC",
                "severity": "INFO" if healthy_async_wait else "WARN",
                "target": culprit,
                "pct": round(sync_pct, 1),
                "est_s": round(sync_est_s, 1),
                "via": "cuda_host_sync",
                "summary": (
                    (
                        f"Coalesced GPU sync wait ({sync_pct:.0f}%, ~{sync_est_s / 60.0:.1f}m at {culprit}) "
                        f"while GPU is healthy (gpu_util={gpu_util_mean:.0f}%)"
                    )
                    if healthy_async_wait and gpu_util_mean is not None
                    else (
                        f"GPU job spent {sync_pct:.0f}% (~{sync_est_s / 60.0:.1f}m) blocked on CUDA host syncs "
                        f"(.item()/.tolist()/.cpu()/synchronize at {culprit})"
                    )
                ),
            })

        cpu_non_torch = (
            float(buckets_pct.get("pure_python", 0.0))
            + float(buckets_pct.get("numpy_cpu", 0.0))
            + float(buckets_pct.get("cpu_ser", 0.0))
        )
        cpu_est_s = elapsed_s * cpu_non_torch / 100.0
        if (
            cpu_non_torch >= ANOMALY_THRESHOLDS["python_cpu_pct"]
            and cpu_est_s >= max(ANOMALY_THRESHOLDS["python_cpu_min_s"], min_elapsed_s)
        ):
            py_cand = next(
                (f for f in top_funcs if str(f.get("via") or "pure_python") in ("pure_python", "numpy_cpu", "cpu_ser")),
                top_funcs[0] if top_funcs else None,
            )
            culprit = (
                _short_func_label(str(py_cand.get("hot_line") or py_cand.get("func") or "unknown"))
                if py_cand
                else "unknown"
            )
            healthy_py_gpu = _is_healthy_gpu_for_python_overhead(gpu_util_mean, culprit)
            anomalies.append({
                "kind": "PYTHON_CPU_BOTTLENECK",
                "severity": "INFO" if healthy_py_gpu else "WARN",
                "target": culprit,
                "pct": round(cpu_non_torch, 1),
                "est_s": round(cpu_est_s, 1),
                "summary": (
                    (
                        f"Overlapped Python/CPU work ({cpu_non_torch:.0f}%, ~{cpu_est_s / 60.0:.1f}m, hot: {culprit}) "
                        f"while GPU is healthy (gpu_util={gpu_util_mean:.0f}%)"
                    )
                    if healthy_py_gpu and gpu_util_mean is not None
                    else f"GPU job spent {cpu_non_torch:.0f}% in Python/NumPy/serialization (~{cpu_est_s / 60.0:.1f}m, hot: {culprit})"
                ),
            })

        io_pct = float(buckets_pct.get("io_wait", 0.0))
        io_est_s = elapsed_s * io_pct / 100.0
        if (
            io_pct >= ANOMALY_THRESHOLDS["io_wait_pct"]
            and io_est_s >= max(ANOMALY_THRESHOLDS["io_wait_min_s"], min_elapsed_s)
        ):
            culprit = _short_func_label(top_funcs[0]["hot_line"]) if top_funcs else "unknown"
            if elapsed_s < ANOMALY_THRESHOLDS["startup_short_job_max_s"] and _looks_startup_load(culprit):
                anomalies.append({
                    "kind": "STARTUP_LOAD_DOMINATED",
                    "severity": "INFO",
                    "target": culprit,
                    "pct": round(io_pct, 1),
                    "est_s": round(io_est_s, 1),
                    "summary": f"Short GPU job spent {io_pct:.0f}% in one-time model load ({culprit}, ~{io_est_s:.0f}s)",
                })
            else:
                anomalies.append({
                    "kind": "IO_OR_WAIT_STALL",
                    "severity": "WARN",
                    "target": culprit,
                    "pct": round(io_pct, 1),
                    "est_s": round(io_est_s, 1),
                    "summary": f"GPU job spent {io_pct:.0f}% in I/O or wait (~{io_est_s / 60.0:.1f}m, hot: {culprit})",
                })

    return anomalies


def scan_job_log_signals(log_path: str) -> dict[str, Any]:
    """Scan a job's raw stdout/stderr log for slow reference kernel fallbacks and in-flight OOM rollbacks."""
    out: dict[str, Any] = {
        "missing_fast_kernels": [],
        "ref_fallback_lines": 0,
        "log_oom_events": 0,
    }
    if not log_path or not os.path.isfile(log_path):
        return out
    missing: list[str] = []
    seen_missing: set[str] = set()
    ref_lines = 0
    oom_events = 0
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if _REF_FALLBACK_RE.search(line):
                    ref_lines += 1
                    for pat, pkg in _SLOW_KERNEL_PATTERNS:
                        if pat.search(line) and pkg not in seen_missing:
                            seen_missing.add(pkg)
                            missing.append(pkg)
                elif "not installed" in line.lower():
                    for pat, pkg in _SLOW_KERNEL_PATTERNS:
                        if pat.search(line) and pkg not in seen_missing:
                            seen_missing.add(pkg)
                            missing.append(pkg)
                if _LOG_OOM_ROLLBACK_RE.search(line):
                    oom_events += 1
    except OSError:
        return out
    out["missing_fast_kernels"] = missing
    out["ref_fallback_lines"] = ref_lines
    out["log_oom_events"] = oom_events
    return out


def parse_step_hb_phases(log_path: str) -> list[dict[str, Any]]:
    """Extract per-phase durations and speeds from `[step-hb]` lines via `velarun.scheduler.budget.parse_step_hb`."""
    if not os.path.isfile(log_path):
        return []
    phase_stats: dict[str, dict[str, Any]] = {}
    phase_order: list[str] = []
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                hb = parse_step_hb(line)
                if not hb:
                    continue
                phase = str(hb.get("phase") or "").strip()
                if not phase:
                    continue
                done = int(hb.get("done") or 0)
                total = int(hb.get("total") or 0)
                spd = float(hb.get("spd_s") or 0.0)
                rec = phase_stats.get(phase)
                if rec is None:
                    rec = {
                        "phase": phase,
                        "done_first": done,
                        "done_max": done,
                        "total": total,
                        "spd_last": spd,
                        "spd_min": spd if spd > 0 else None,
                        "spd_max": spd if spd > 0 else 0.0,
                        "hb_count": 1,
                    }
                    phase_stats[phase] = rec
                    phase_order.append(phase)
                else:
                    rec["hb_count"] += 1
                    if done > rec["done_max"]:
                        rec["done_max"] = done
                    if total > rec["total"]:
                        rec["total"] = total
                    if spd > 0:
                        rec["spd_last"] = spd
                        rec["spd_min"] = spd if rec["spd_min"] is None else min(rec["spd_min"], spd)
                        rec["spd_max"] = max(rec["spd_max"], spd)
    except OSError:
        return []

    out: list[dict[str, Any]] = []
    for p in phase_order:
        r = phase_stats[p]
        d_first = int(r["done_first"])
        d_max = int(r["done_max"])
        if d_first > 1 and d_max > d_first:
            session_items = d_max - d_first
        elif d_first > 1 and d_max == d_first and int(r["hb_count"]) == 1:
            session_items = 1
        else:
            session_items = d_max
        est_s = float(session_items) * float(r["spd_last"]) if (session_items > 0 and float(r["spd_last"]) > 0.0) else 0.0
        out.append({
            "phase": p,
            "done": d_max,
            "done_first": d_first,
            "done_last": d_max,
            "session_items": int(session_items),
            "total": int(r["total"]),
            "spd_last": round(float(r["spd_last"]), 3),
            "spd_min": round(float(r["spd_min"]), 3) if r["spd_min"] is not None else 0.0,
            "spd_max": round(float(r["spd_max"]), 3),
            "est_phase_s": round(est_s, 1),
        })
    return out


__all__ = [
    "ANOMALY_THRESHOLDS",
    "_is_coalesced_sync_boundary",
    "_is_healthy_gpu_async_wait",
    "_looks_startup_load",
    "_short_func_label",
    "detect_gpu_underutilized_anomaly",
    "detect_profile_anomalies",
    "parse_step_hb_phases",
    "scan_job_log_signals",
]
