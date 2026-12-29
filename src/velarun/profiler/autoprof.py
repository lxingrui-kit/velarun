#!/usr/bin/env python3
"""Zero-touch lightweight statistical performance probe (`vr-prof`).

Automatically attached to child jobs spawned by `velarun.scheduler` via
`velarun/profiler/hook/sitecustomize.py` + `PYTHONPATH`. Runs a low-frequency
daemon thread (`sys._current_frames()`, 4 Hz default, <0.1% overhead, zero CUDA sync,
zero RNG side effects) to surface hotspots, CPU/IO stalls on GPU jobs, slow `[step-hb]`
phases, and typed machine-readable optimization tickets (`perf_ticket.json`).
"""
from __future__ import annotations

import argparse
import atexit
from collections import Counter, deque
from datetime import datetime, timezone
import glob
import json
import linecache
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Literal, Sequence, TypedDict

_ACTIVE_SAMPLER: AutoProfSampler | None = None

_IO_WAIT_MODS = frozenset({
    "socket", "ssl", "http", "urllib", "urllib3", "requests", "httpx",
    "subprocess", "selectors", "select", "poll", "threading", "queue",
    "multiprocessing", "concurrent", "asyncio", "shutil", "pathlib",
    "posixpath", "ntpath", "huggingface_hub", "fsspec", "filelock",
})
_CPU_SER_MODS = frozenset({
    "json", "gzip", "zlib", "bz2", "lzma", "pickle", "re", "csv",
    "base64", "tarfile", "zipfile", "tokenizers", "regex", "yaml",
})
_NUMPY_MODS = frozenset({"numpy", "scipy", "pandas"})
_TORCH_MODS = frozenset({
    "torch", "triton", "triton_kernels", "vllm", "transformers", "flash_attn",
    "flashinfer", "xformers", "bitsandbytes", "accelerate", "peft",
    "celeris", "fla", "liger_kernel", "causal_conv1d", "mamba_ssm",
    "einops", "safetensors", "tvm_ffi", "cutlass", "nvrtc", "cuda", "cupy",
})

_STEP_HB_PARSE_RE = re.compile(
    r"\[step-hb\]\s*phase=([^\s]+)(?:.*?done=(\d+)/(\d+))?(?:.*?spd=([0-9.]+)s/item)?"
)

_DEFAULT_GUARDRAILS = [
    "output_parity: preserve numerical/token parity against baseline on deterministic tests",
    "vram_ceiling: keep peak VRAM below target GPU budget without triggering OOM fallback",
    "algorithm_invariance: do not alter mathematical definitions, seeds, or evaluation graders",
]


def _norm_path(p: str) -> str:
    try:
        return os.path.normcase(os.path.realpath(p))
    except OSError:
        return os.path.normcase(os.path.abspath(p))


from velarun._primitives import (
    atomic_write_json as _atomic_write_json,
    atomic_write_text as _atomic_write_text,
    env_any as _env_any,
)


_ALL_BUCKETS = (
    "torch_ops",
    "cusolver_linalg",
    "cuda_host_sync",
    "numpy_cpu",
    "pure_python",
    "cpu_ser",
    "io_wait",
)

_CUSOLVER_LINE_RE = re.compile(
    r"(?:torch\.)?linalg\.(?:svd|svdvals|eigh|eigvalsh|qr|pinv|lstsq)\b|\btorch\.svd\b|\.(?:svdvals|eigvalsh|eigh|pinv|lstsq)\s*\("
)
_CUDA_SYNC_LINE_RE = re.compile(
    r"\.item\s*\(|\.tolist\s*\(|\.cpu\s*\(|\.numpy\s*\(|cuda\.synchronize\s*\("
)
_TORCH_CEXT_LINE_RE = re.compile(r"\b(?:torch|F)\.[A-Za-z_][A-Za-z0-9_]*")


def _classify_source_line(filename: str, lineno: int) -> str:
    """Attribute C-extension leaf calls on project frames to cuSOLVER / host-sync / torch_ops."""
    if not filename or filename.startswith("<") or lineno <= 0:
        return "pure_python"
    line = linecache.getline(filename, lineno)
    if not line:
        return "pure_python"
    code_part = line.split("#", 1)[0]
    if _CUSOLVER_LINE_RE.search(code_part):
        return "cusolver_linalg"
    if _CUDA_SYNC_LINE_RE.search(code_part):
        return "cuda_host_sync"
    if _TORCH_CEXT_LINE_RE.search(code_part):
        return "torch_ops"
    return "pure_python"


def _classify_external_bucket(filename: str, func_name: str, mod_name: str) -> str:
    top_mod = (mod_name or "").split(".", 1)[0].lower()
    if top_mod == "time" and func_name == "sleep":
        return "io_wait"
    if top_mod in _TORCH_MODS:
        return "torch_ops"
    if top_mod in _NUMPY_MODS:
        return "numpy_cpu"
    if top_mod in _CPU_SER_MODS:
        return "cpu_ser"
    if top_mod in _IO_WAIT_MODS:
        return "io_wait"
    low_fn = (filename or "").replace("\\", "/").lower()
    if any(
        tok in low_fn
        for tok in (
            "/torch/", "/triton/", "/vllm/", "/transformers/",
            "/celeris/", "/fla/", "/liger_kernel/", "/causal_conv1d/",
            "/mamba_ssm/", "/flashinfer/", "/safetensors/", "/tvm_ffi/",
        )
    ):
        return "torch_ops"
    if "/numpy/" in low_fn or "/scipy/" in low_fn:
        return "numpy_cpu"
    if "/json/" in low_fn or "/gzip" in low_fn or "/tokenizers/" in low_fn:
        return "cpu_ser"
    if "/urllib" in low_fn or "/requests/" in low_fn or "/huggingface_hub/" in low_fn or "/subprocess" in low_fn:
        return "io_wait"
    return "pure_python"


def _is_ignored_internal(rel_posix: str) -> bool:
    return (
        rel_posix.endswith("profiler/autoprof.py")
        or "/profiler/hook/" in rel_posix
        or rel_posix.endswith("/autoprof.py")
        or rel_posix == "autoprof.py"
    )


def _short_func_label(func_key: str) -> str:
    if ":" not in func_key:
        return func_key
    fpath, rest = func_key.split(":", 1)
    return f"{os.path.basename(fpath)}:{rest}"


_STARTUP_LOAD_MARKERS = (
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


def _looks_startup_load(target: str) -> bool:
    low = (target or "").lower()
    return any(tok in low for tok in _STARTUP_LOAD_MARKERS)


_COALESCED_SYNC_MARKERS: tuple[str, ...] = (
    "_flush_step_tokens",
    "_drain_async_token_flush",
    "batch_flush",
    "wait_stream",
    "drain_async",
)


def _is_coalesced_sync_boundary(target: str) -> bool:
    """Return True when the sync call site is a known coalesced batch-boundary flush."""
    low = (target or "").lower()
    return any(tok in low for tok in _COALESCED_SYNC_MARKERS)


def _is_healthy_gpu_async_wait(gpu_util_pct: float | None, culprit: str) -> bool:
    """Return True when high GPU util shows CPU is merely awaiting async GPU kernels, not stalling them.

    - Coalesced batch-boundary flushes (e.g. every N decode steps) naturally block CPU while waiting
      for queued CUDA Graph replays / kernels to finish: >= 55% GPU util is healthy async wait.
    - Arbitrary call sites (e.g. inner-loop `.item()`) stay flagged up to 75% GPU util so genuine
      per-step host sync stalls are never masked.
    """
    if gpu_util_pct is None:
        return False
    if _is_coalesced_sync_boundary(culprit):
        return float(gpu_util_pct) >= 55.0
    return float(gpu_util_pct) >= 75.0


def detect_profile_anomalies(
    *,
    elapsed_s: float,
    samples: int,
    is_gpu: bool,
    buckets_pct: dict[str, float],
    top_funcs: list[dict[str, Any]],
    min_elapsed_s: float = 30.0,
    min_samples: int = 20,
    gpu_util_mean: float | None = None,
) -> list[dict[str, Any]]:
    """Detect coarse performance outliers (dominant hotspot, CPU stall, I/O stall on GPU job)."""
    if elapsed_s < min_elapsed_s or samples < min_samples:
        return []
    anomalies: list[dict[str, Any]] = []

    if top_funcs:
        top0 = top_funcs[0]
        self_pct = float(top0.get("self_pct", 0.0))
        est_s = float(top0.get("est_s", 0.0))
        via = str(top0.get("via", "pure_python"))
        hot_line = str(top0.get("hot_line") or top0.get("func") or "?")
        if self_pct >= 55.0 and est_s >= max(60.0, min_elapsed_s):
            anomalies.append({
                "kind": "DOMINANT_HOTSPOT",
                "severity": "WARN",
                "target": hot_line,
                "pct": round(self_pct, 1),
                "est_s": round(est_s, 1),
                "via": via,
                "summary": f"{_short_func_label(hot_line)} accounts for {self_pct:.0f}% (~{est_s / 60.0:.1f}m, via {via})",
            })

    if is_gpu:
        cusolver_pct = float(buckets_pct.get("cusolver_linalg", 0.0))
        cusolver_est_s = elapsed_s * cusolver_pct / 100.0
        if cusolver_pct >= 20.0 and cusolver_est_s >= max(15.0, min_elapsed_s * 0.5):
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
        if sync_pct >= 25.0 and sync_est_s >= max(20.0, min_elapsed_s * 0.5):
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
        if cpu_non_torch >= 35.0 and cpu_est_s >= max(45.0, min_elapsed_s):
            culprit = _short_func_label(top_funcs[0]["hot_line"]) if top_funcs else "unknown"
            anomalies.append({
                "kind": "PYTHON_CPU_BOTTLENECK",
                "severity": "WARN",
                "target": culprit,
                "pct": round(cpu_non_torch, 1),
                "est_s": round(cpu_est_s, 1),
                "summary": f"GPU job spent {cpu_non_torch:.0f}% in Python/NumPy/serialization (~{cpu_est_s / 60.0:.1f}m, hot: {culprit})",
            })

        io_pct = float(buckets_pct.get("io_wait", 0.0))
        io_est_s = elapsed_s * io_pct / 100.0
        if io_pct >= 30.0 and io_est_s >= max(45.0, min_elapsed_s):
            culprit = _short_func_label(top_funcs[0]["hot_line"]) if top_funcs else "unknown"
            if elapsed_s < 180.0 and _looks_startup_load(culprit):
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
    r"CUDA OOM\s*->\s*rollback|B\d+\s*(?:→|->)\s*B\d+\s+OOM|torch\.OutOfMemoryError|CUDA out of memory",
    re.IGNORECASE,
)


def _pct_summary_local(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    s = sorted(float(x) for x in vals)
    n = len(s)
    return {
        "mean": round(sum(s) / float(n), 2),
        "p50": round(s[min(n - 1, int(0.50 * (n - 1)))], 2),
        "p95": round(s[min(n - 1, int(0.95 * (n - 1)))], 2),
        "max": round(s[-1], 2),
    }


def _query_visible_gpu_telemetry() -> dict[str, float] | None:
    """Query live hardware telemetry for this process's visible GPU (zero-fork NVML first, `nvidia-smi` fallback)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    target_idx: int | None = 0
    if cvd is not None:
        raw = cvd.strip()
        if raw in ("", "-1", "none", "NoDevFiles"):
            return None
        first = raw.split(",")[0].strip()
        if first.isdigit():
            target_idx = int(first)
        else:
            target_idx = None

    # Fast path: in-process ctypes NVML (<0.5ms, zero subprocess fork!)
    try:
        from velarun.scheduler._nvml import nvml_gpu_metrics  # type: ignore[import-not-found]

        nv = nvml_gpu_metrics()
        if isinstance(nv, dict) and nv:
            if target_idx is not None and target_idx in nv:
                return dict(nv[target_idx])
            return dict(next(iter(nv.values())))
    except Exception:
        pass

    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except Exception:
        return None
    chosen: dict[str, float] | None = None
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            rec: dict[str, float] = {
                "used_gb": round(float(parts[1]) / 1024.0, 3),
                "total_gb": round(float(parts[2]) / 1024.0, 3),
                "gpu_util_pct": float(parts[3]),
                "mem_util_pct": float(parts[4]),
            }
            if len(parts) >= 6:
                try:
                    rec["power_w"] = float(parts[5])
                except ValueError:
                    pass
            if target_idx is None or idx == target_idx:
                return rec
            if chosen is None:
                chosen = rec
        except ValueError:
            continue
    return chosen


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


_CELERIS_ADDITIVE_COUNTERS = frozenset({
    "captures",
    "graph_replays",
    "eager_steps",
    "bucket_padded_steps",
    "parity_checks_passed",
    "parity_checks_failed",
    "soft_preempts",
    "watermark_pauses",
    "token_budget_pauses",
    "token_budget_adjustments",
    "spec_draft_steps",
    "spec_accepted_tokens",
    "radix_prefix_hits",
    "radix_prefix_lookups",
    "hybrid_prefix_hits",
})
_CELERIS_LIST_FIELDS = ("downgrades", "alerts", "missing_fast_kernels")
_GRAPH_MODE_RANK = {"eager": 0, "piecewise": 1, "full": 2}


def _merge_celeris_metrics(prev: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Accumulate multi-call Celeris telemetry counters instead of clobbering earlier arms/tasks."""
    merged = dict(prev)
    for k, v in new.items():
        if k in _CELERIS_ADDITIVE_COUNTERS or k in _CELERIS_LIST_FIELDS or k in ("calls", "active_mode", "requested_mode"):
            continue
        if k == "max_active_tokens":
            try:
                merged[k] = max(int(prev.get(k) or 0), int(v or 0))
            except (TypeError, ValueError):
                merged[k] = v
        elif k == "math_sdpa_fallback":
            merged[k] = bool(prev.get(k)) or bool(v)
        else:
            merged[k] = v
    # Preserve worst-case `active_mode` (`eager` < `piecewise` < `full`), never last-call-wins!
    prev_am = str(prev.get("active_mode") or "").strip().lower()
    new_am = str(new.get("active_mode") or "").strip().lower()
    if prev_am in _GRAPH_MODE_RANK and new_am in _GRAPH_MODE_RANK:
        merged["active_mode"] = prev_am if _GRAPH_MODE_RANK[prev_am] <= _GRAPH_MODE_RANK[new_am] else new_am
    elif new_am:
        merged["active_mode"] = new_am
    elif prev_am:
        merged["active_mode"] = prev_am
    # Preserve highest requested graph mode (`full` > `piecewise` > `eager`) so prior downgrades are never masked
    prev_rm = str(prev.get("requested_mode") or "").strip().lower()
    new_rm = str(new.get("requested_mode") or "").strip().lower()
    if prev_rm in _GRAPH_MODE_RANK and new_rm in _GRAPH_MODE_RANK:
        merged["requested_mode"] = prev_rm if _GRAPH_MODE_RANK[prev_rm] >= _GRAPH_MODE_RANK[new_rm] else new_rm
    elif new_rm:
        merged["requested_mode"] = new_rm
    elif prev_rm:
        merged["requested_mode"] = prev_rm
    for k in _CELERIS_ADDITIVE_COUNTERS:
        if k in prev or k in new:
            try:
                merged[k] = int(prev.get(k) or 0) + int(new.get(k) or 0)
            except (TypeError, ValueError):
                merged[k] = new.get(k, prev.get(k))
    for k in _CELERIS_LIST_FIELDS:
        if k in prev or k in new:
            combined: list[Any] = []
            seen_items: set[str] = set()
            for src in (prev.get(k) or (), new.get(k) or ()):
                if isinstance(src, (list, tuple)):
                    for it in src:
                        s_it = str(it)
                        if k == "missing_fast_kernels":
                            if s_it not in seen_items:
                                seen_items.add(s_it)
                                combined.append(it)
                        else:
                            if len(combined) < 64:
                                combined.append(it)
            merged[k] = combined
    merged["calls"] = int(prev.get("calls") or 1) + 1
    return merged


class AutoProfSampler:
    """Background low-frequency main-thread call-stack sampler with built-in GPU telemetry."""

    def __init__(
        self,
        *,
        out_path: str,
        job_name: str,
        repo_root: str,
        is_gpu: bool = True,
        interval_s: float = 0.25,
        flush_s: float = 30.0,
        gpu_tel_interval_s: float = 5.0,
        min_anomaly_elapsed_s: float = 30.0,
        min_anomaly_samples: int = 20,
    ) -> None:
        self.out_path = str(out_path)
        self.job_name = str(job_name)
        self.repo_root_norm = _norm_path(repo_root)
        self.repo_root_prefix = self.repo_root_norm + os.sep
        self.is_gpu = bool(is_gpu)
        self.interval_s = max(0.02, float(interval_s))
        self.flush_s = max(1.0, float(flush_s))
        self.gpu_tel_interval_s = max(1.0, float(gpu_tel_interval_s))
        self.min_anomaly_elapsed_s = float(min_anomaly_elapsed_s)
        self.min_anomaly_samples = int(min_anomaly_samples)

        self._main_ident = threading.main_thread().ident
        self._t0 = time.time()
        self._last_flush = self._t0
        self._last_gpu_tel = 0.0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

        self._samples = 0
        self._self_func: Counter[str] = Counter()
        self._incl_func: Counter[str] = Counter()
        self._func_lines: dict[str, Counter[int]] = {}
        self._func_buckets: dict[str, Counter[str]] = {}
        self._func_leaves: dict[str, Counter[str]] = {}
        self._buckets: Counter[str] = Counter()
        self._counters: Counter[str] = Counter()
        self._metrics: dict[str, Any] = {}
        self._path_cache: dict[str, str | None] = {}
        self._code_cache: dict[Any, tuple[str | None, str]] = {}
        self._line_bucket_cache: dict[tuple[str, int], str] = {}
        self._gpu_vram_gb: list[float] = []
        self._gpu_util_pct: list[float] = []
        self._gpu_mem_util_pct: list[float] = []
        self._gpu_power_w: list[float] = []
        self._gpu_total_gb: float = 0.0
        self._recent_buckets: deque[tuple[float, str, str]] = deque(maxlen=2000)
        self._recent_gpu_util: deque[tuple[float, float]] = deque(maxlen=120)
        self._py_overhead_alert_ts: float = 0.0
        self._cusolver_alert_ts: float = 0.0
        self._cuda_sync_alert_ts: float = 0.0
        self._py_overhead_alert_cooldown_s: float = 180.0
        self._current_segment: str | None = None
        self._segment_t0: float = 0.0
        self._segment_samples: int = 0
        self._segment_buckets: Counter[str] = Counter()
        self._segment_self_func: Counter[str] = Counter()
        self._segments: list[dict[str, Any]] = []
        self._startup_done: bool = False
        self._startup_end_ts: float = 0.0
        self._startup_reason: str = ""
        self._startup_samples: int = 0
        self._startup_buckets: Counter[str] = Counter()
        self._startup_funcs: Counter[str] = Counter()
        self._startup_func_leaves: dict[str, Counter[str]] = {}
        self._startup_profile_dict: dict[str, Any] | None = None
        self.alerts_emitted: list[str] = []

    def _finalize_current_segment_locked(self, now: float) -> dict[str, Any] | None:
        if self._current_segment is None:
            return None
        el = round(max(0.0, now - self._segment_t0), 2)
        tot = int(self._segment_samples)
        denom = float(max(1, tot))
        bp = {
            k: round(100.0 * float(self._segment_buckets.get(k, 0)) / denom, 1)
            for k in _ALL_BUCKETS
        }
        top_f = [
            {"func": fk, "self_pct": round(100.0 * float(c) / denom, 1)}
            for fk, c in self._segment_self_func.most_common(5)
        ]
        return {
            "name": self._current_segment,
            "elapsed_s": el,
            "samples": tot,
            "buckets_pct": bp,
            "top_funcs": top_f,
        }

    def begin_segment(self, name: str) -> None:
        """Start a named profiling segment (e.g. per ResidentChainRunner task) storing per-segment buckets."""
        seg_name = str(name or "").strip()
        if not seg_name:
            return
        now = time.time()
        with self._lock:
            prev = self._finalize_current_segment_locked(now)
            if prev is not None:
                self._segments.append(prev)
            self._current_segment = seg_name
            self._segment_t0 = now
            self._segment_samples = 0
            self._segment_buckets = Counter()
            self._segment_self_func = Counter()

    def inc_counter(self, name: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[str(name)] += int(delta)

    def set_metric(self, name: str, value: Any) -> None:
        key = str(name)
        with self._lock:
            prev = self._metrics.get(key)
            if key == "celeris" and isinstance(prev, dict) and isinstance(value, dict):
                self._metrics[key] = _merge_celeris_metrics(prev, value)
            elif isinstance(value, dict):
                self._metrics[key] = dict(value)
            else:
                self._metrics[key] = value

    def _rel_repo_path(self, raw_filename: str) -> str | None:
        if raw_filename in self._path_cache:
            return self._path_cache[raw_filename]
        if not raw_filename or raw_filename.startswith("<"):
            self._path_cache[raw_filename] = None
            return None
        norm = _norm_path(raw_filename)
        if norm.startswith(self.repo_root_prefix):
            rel = norm[len(self.repo_root_prefix):].replace("\\", "/")
            if _is_ignored_internal(rel):
                self._path_cache[raw_filename] = None
                return None
            self._path_cache[raw_filename] = rel
            return rel
        self._path_cache[raw_filename] = None
        return None

    def sample_once(self) -> bool:
        """Capture one call-stack snapshot of the main thread."""
        frames = sys._current_frames()
        frame = frames.get(self._main_ident)
        if frame is None:
            return False

        leaf_bucket: str | None = None
        leaf_ext_label: str | None = None
        gc_leaf_hit: bool = False
        innermost_proj: tuple[str, int] | None = None
        innermost_proj_raw: tuple[str, int] | None = None
        seen_proj_funcs: set[str] = set()

        cur = frame
        depth = 0
        code_cache = self._code_cache
        while cur is not None and depth < 128:
            code = cur.f_code
            cached = code_cache.get(code)
            if cached is None:
                fname = code.co_filename
                fn_name = code.co_name
                rel = self._rel_repo_path(fname)
                if rel is not None:
                    cached = (f"{rel}:{fn_name}", "")
                else:
                    mod_name = str(cur.f_globals.get("__name__", "")) if cur.f_globals else ""
                    top_m = mod_name.split(".", 1)[0] if mod_name else ""
                    ext_b = _classify_external_bucket(fname, fn_name, mod_name)
                    ext_lbl = f"{top_m}:{fn_name}" if top_m else f"{os.path.basename(fname or '?')}:{fn_name}"
                    cached = (None, f"{ext_b}\t{ext_lbl}")
                if len(code_cache) >= 4096:
                    code_cache.clear()
                code_cache[code] = cached

            fkey_cached, ext_meta = cached
            if fkey_cached is not None:
                if innermost_proj is None:
                    innermost_proj = (fkey_cached, int(cur.f_lineno))
                    innermost_proj_raw = (code.co_filename, int(cur.f_lineno))
                seen_proj_funcs.add(fkey_cached)
            else:
                ext_bucket, _, ext_lbl = ext_meta.partition("\t")
                if leaf_ext_label is None and ext_lbl and not ext_lbl.startswith(("threading:", "selectors:", "queue:")):
                    if not gc_leaf_hit:
                        src_ln = linecache.getline(code.co_filename, int(cur.f_lineno))
                        if "gc.collect(" in src_ln:
                            gc_leaf_hit = True
                            ext_lbl = f"{ext_lbl}[gc.collect]"
                    leaf_ext_label = ext_lbl
                if leaf_bucket is None and ext_bucket != "pure_python":
                    leaf_bucket = ext_bucket

            cur = cur.f_back
            depth += 1

        if leaf_bucket is None and innermost_proj_raw is not None:
            lb_cache = self._line_bucket_cache
            line_bucket = lb_cache.get(innermost_proj_raw)
            if line_bucket is None:
                line_bucket = _classify_source_line(innermost_proj_raw[0], innermost_proj_raw[1])
                if len(lb_cache) >= 8192:
                    lb_cache.clear()
                lb_cache[innermost_proj_raw] = line_bucket
            bucket = line_bucket
        else:
            bucket = leaf_bucket or "pure_python"
        ext_culprit = leaf_ext_label if leaf_ext_label else f"<external>:{bucket}"
        culprit_ref = (
            f"{innermost_proj[0]}:L{innermost_proj[1]}"
            if innermost_proj is not None
            else ext_culprit
        )
        now_s = time.time()
        with self._lock:
            self._samples += 1
            self._buckets[bucket] += 1
            self._recent_buckets.append((now_s, bucket, culprit_ref))
            if innermost_proj is not None:
                fkey, ln = innermost_proj
                self._self_func[fkey] += 1
                self._func_lines.setdefault(fkey, Counter())[ln] += 1
                self._func_buckets.setdefault(fkey, Counter())[bucket] += 1
                if leaf_ext_label:
                    self._func_leaves.setdefault(fkey, Counter())[leaf_ext_label] += 1
            else:
                self._self_func[ext_culprit] += 1
                self._func_buckets.setdefault(ext_culprit, Counter())[bucket] += 1
                if leaf_ext_label:
                    self._func_leaves.setdefault(ext_culprit, Counter())[leaf_ext_label] += 1
            if self._current_segment is not None:
                self._segment_samples += 1
                self._segment_buckets[bucket] += 1
                seg_k = innermost_proj[0] if innermost_proj is not None else ext_culprit
                self._segment_self_func[seg_k] += 1
            if not self._startup_done:
                self._startup_samples += 1
                self._startup_buckets[bucket] += 1
                if innermost_proj is not None:
                    sf_key = f"{innermost_proj[0]}:L{innermost_proj[1]}"
                elif leaf_ext_label:
                    sf_key = leaf_ext_label
                else:
                    sf_key = f"<external>:{bucket}"
                self._startup_funcs[sf_key] += 1
                leaf_tag = leaf_ext_label or bucket
                self._startup_func_leaves.setdefault(sf_key, Counter())[leaf_tag] += 1
            for fkey in seen_proj_funcs:
                self._incl_func[fkey] += 1
        return True

    def mark_startup_done(self, reason: str = "", *, emit: bool = True, top_k: int = 5) -> dict[str, Any] | None:
        """Freeze the startup profiling window and emit a compact Top-K `[StartupProfile]` line once."""
        now = time.time()
        with self._lock:
            if self._startup_done:
                return self._startup_profile_dict
            self._startup_done = True
            self._startup_end_ts = now
            self._startup_reason = str(reason or "")
            boot_s = max(0.0, now - self._t0)
            tot = int(self._startup_samples)
            buckets_copy = dict(self._startup_buckets)
            top_items = self._startup_funcs.most_common(max(1, int(top_k)))
            leaves_copy = {
                k: (self._startup_func_leaves[k].most_common(1)[0][0] if self._startup_func_leaves.get(k) else "")
                for k, _ in top_items
            }
        denom = float(max(1, tot))
        bp = {k: round(100.0 * float(buckets_copy.get(k, 0)) / denom, 1) for k in _ALL_BUCKETS}
        top_list: list[dict[str, Any]] = []
        top_bits: list[str] = []
        for fk, cnt in top_items:
            pct = 100.0 * float(cnt) / denom
            est_s = boot_s * float(cnt) / denom
            leaf = leaves_copy.get(fk) or ""
            short_fk = _short_func_label(fk)
            top_list.append({
                "target": fk,
                "est_s": round(est_s, 1),
                "pct": round(pct, 1),
                "leaf": leaf,
            })
            if pct >= 3.0 or len(top_bits) < 3:
                via_s = f",{leaf}" if (leaf and leaf != fk and leaf != short_fk) else ""
                top_bits.append(f"{short_fk}={est_s:.1f}s({pct:.0f}%{via_s})")
        prof = {
            "job": self.job_name,
            "boot_s": round(boot_s, 2),
            "samples": tot,
            "reason": str(reason or ""),
            "buckets_pct": bp,
            "top": top_list,
        }
        with self._lock:
            self._startup_profile_dict = prof
        min_emit_s = 0.0 if os.environ.get("VR_STARTUP_PROFILE_ALL", "0").strip() == "1" else 3.0
        if emit and boot_s >= min_emit_s and tot >= 2:
            b_line = (
                f"io={bp['io_wait']:.0f}% torch={bp['torch_ops']:.0f}% "
                f"py={bp['pure_python']:.0f}% ser={bp['cpu_ser']:.0f}%"
            )
            top_s = ", ".join(top_bits) if top_bits else "none"
            print(
                f"[StartupProfile] job={self.job_name} boot={boot_s:.1f}s [{b_line}] | top: {top_s}",
                flush=True,
            )
        return prof

    def sample_gpu_telemetry_once(self) -> bool:
        """Capture one non-blocking GPU hardware sample (independent of outer scheduler)."""
        if not self.is_gpu:
            return False
        rec = _query_visible_gpu_telemetry()
        if not rec:
            return False
        now_s = time.time()
        with self._lock:
            if len(self._gpu_vram_gb) < 20000:
                self._gpu_vram_gb.append(float(rec["used_gb"]))
                self._gpu_util_pct.append(float(rec["gpu_util_pct"]))
                self._gpu_mem_util_pct.append(float(rec["mem_util_pct"]))
                if "power_w" in rec:
                    self._gpu_power_w.append(float(rec["power_w"]))
            self._recent_gpu_util.append((now_s, float(rec["gpu_util_pct"])))
            if rec.get("total_gb", 0.0) > 0:
                self._gpu_total_gb = float(rec["total_gb"])
        return True

    def _build_gpu_telemetry_locked(self, elapsed_s: float) -> dict[str, Any] | None:
        if not self._gpu_vram_gb and not self._gpu_util_pct:
            return None
        payload: dict[str, Any] = {
            "samples": max(len(self._gpu_vram_gb), len(self._gpu_util_pct)),
            "gpu_util_pct": _pct_summary_local(self._gpu_util_pct),
            "mem_util_pct": _pct_summary_local(self._gpu_mem_util_pct),
            "vram_used_gb": _pct_summary_local(self._gpu_vram_gb),
            "vram_total_gb": round(float(self._gpu_total_gb), 2),
            "job_name": self.job_name,
            "elapsed_s": round(float(elapsed_s), 2),
        }
        if self._gpu_power_w:
            payload["power_w"] = _pct_summary_local(self._gpu_power_w)
        return payload

    def build_snapshot(self, *, finished: bool = False) -> dict[str, Any]:
        now = time.time()
        elapsed_s = max(0.0, now - self._t0)
        with self._lock:
            total = self._samples
            buckets_copy = dict(self._buckets)
            self_top = self._self_func.most_common(12)
            incl_copy = dict(self._incl_func)
            lines_copy = {k: v.most_common(1) for k, v in self._func_lines.items()}
            fbuckets_copy = {k: v.most_common(1) for k, v in self._func_buckets.items()}
            fleaves_copy = {k: v.most_common(1) for k, v in self._func_leaves.items()}
            counters_copy = {k: int(v) for k, v in self._counters.items()}
            metrics_copy = dict(self._metrics)
            gpu_tel_copy = self._build_gpu_telemetry_locked(elapsed_s)
            segments_copy = list(self._segments)
            cur_seg = self._finalize_current_segment_locked(now)
            if cur_seg is not None:
                segments_copy.append(cur_seg)

        denom = float(max(1, total))
        buckets_pct = {
            k: round(100.0 * float(buckets_copy.get(k, 0)) / denom, 1)
            for k in _ALL_BUCKETS
        }

        top_funcs: list[dict[str, Any]] = []
        for fkey, cnt in self_top:
            self_pct = 100.0 * float(cnt) / denom
            incl_pct = 100.0 * float(incl_copy.get(fkey, cnt)) / denom
            est_s = elapsed_s * float(cnt) / denom
            top_ln = lines_copy.get(fkey)
            hot_line = f"{fkey}:L{top_ln[0][0]}" if top_ln else fkey
            top_b = fbuckets_copy.get(fkey)
            via = top_b[0][0] if top_b else "pure_python"
            top_lf = fleaves_copy.get(fkey)
            leaf_lbl = top_lf[0][0] if top_lf else ""
            if (
                leaf_lbl
                and leaf_lbl != hot_line
                and leaf_lbl != fkey
                and (
                    leaf_lbl.startswith(("velarun:", "gc:", "ssl:", "huggingface_hub:"))
                    or "[gc.collect]" in leaf_lbl
                )
            ):
                hot_line = f"{hot_line} ({leaf_lbl})"
            tf_rec: dict[str, Any] = {
                "func": fkey,
                "self_pct": round(self_pct, 1),
                "incl_pct": round(incl_pct, 1),
                "est_s": round(est_s, 1),
                "hot_line": hot_line,
                "via": via,
            }
            if leaf_lbl:
                tf_rec["leaf"] = leaf_lbl
            top_funcs.append(tf_rec)

        _gpu_util_mean_snap: float | None = None
        if isinstance(gpu_tel_copy, dict):
            _gu_d = gpu_tel_copy.get("gpu_util_pct")
            if isinstance(_gu_d, dict) and _gu_d.get("mean") is not None:
                _gpu_util_mean_snap = float(_gu_d["mean"])
        anomalies = (
            []
            if getattr(self, "_is_orchestrator", False)
            else detect_profile_anomalies(
                elapsed_s=elapsed_s,
                samples=total,
                is_gpu=self.is_gpu,
                buckets_pct=buckets_pct,
                top_funcs=top_funcs,
                min_elapsed_s=self.min_anomaly_elapsed_s,
                min_samples=self.min_anomaly_samples,
                gpu_util_mean=_gpu_util_mean_snap,
            )
        )

        top_bits = [
            f"{_short_func_label(f['func'])}({f['self_pct']:.0f}%)"
            for f in top_funcs[:2]
            if f["self_pct"] >= 5.0
        ]
        if top_bits:
            extra_b = ""
            if buckets_pct.get("cusolver_linalg", 0.0) > 0.0:
                extra_b += f" cusolver={buckets_pct['cusolver_linalg']:.0f}%"
            if buckets_pct.get("cuda_host_sync", 0.0) > 0.0:
                extra_b += f" sync={buckets_pct['cuda_host_sync']:.0f}%"
            compact = (
                f"top={' | '.join(top_bits)} "
                f"[torch={buckets_pct['torch_ops']:.0f}%{extra_b} py={buckets_pct['pure_python']:.0f}% "
                f"np={buckets_pct['numpy_cpu']:.0f}% io={buckets_pct['io_wait']:.0f}%]"
            )
        else:
            compact = f"samples={total} elapsed={elapsed_s:.0f}s"

        return {
            "schema_ver": 1,
            "job": self.job_name,
            "pid": os.getpid(),
            "is_gpu": self.is_gpu,
            "elapsed_s": round(elapsed_s, 2),
            "samples": int(total),
            "interval_ms": int(round(self.interval_s * 1000.0)),
            "finished": bool(finished),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "buckets_pct": buckets_pct,
            "top_funcs": top_funcs,
            "counters": counters_copy,
            "metrics": metrics_copy,
            "segments": segments_copy,
            "startup_profile": self._startup_profile_dict,
            "gpu_telemetry": gpu_tel_copy,
            "anomalies": anomalies,
            "compact_line": compact,
        }

    def _maybe_emit_python_overhead_alert(self, snap: dict[str, Any]) -> str | None:
        if not self.is_gpu:
            return None
        try:
            thresh_pct = float(os.environ.get("VR_ALERT_PY_PCT", "30.0"))
        except ValueError:
            thresh_pct = 30.0
        if thresh_pct <= 0.0:
            return None
        try:
            min_elapsed = float(os.environ.get("VR_ALERT_PY_MIN_ELAPSED_S", "120.0"))
        except ValueError:
            min_elapsed = 120.0
        try:
            min_samples = int(os.environ.get("VR_ALERT_PY_MIN_SAMPLES", "60"))
        except ValueError:
            min_samples = 60
        elapsed_s = float(snap.get("elapsed_s", 0.0))
        samples = int(snap.get("samples", 0))
        if elapsed_s < min_elapsed or samples < min_samples:
            return None

        now = time.time()
        # Evaluate steady-state recent sliding window (last 90s for stack samples, 60s for GPU util)
        # so one-time cold startup / model load / Triton JIT never poisons alerts minutes later.
        win_py_pct: float | None = None
        win_cusolver_pct: float | None = None
        win_sync_pct: float | None = None
        win_samples = 0
        win_gpu_util: float | None = None
        win_culprit: str | None = None
        win_cusolver_culprit: str | None = None
        win_sync_culprit: str | None = None
        with self._lock:
            cutoff_b = now - 90.0
            recent_rows = [row for row in self._recent_buckets if row[0] >= cutoff_b]
            if len(recent_rows) >= max(30, min_samples // 2):
                win_samples = len(recent_rows)
                py_rows = [row for row in recent_rows if row[1] in ("pure_python", "numpy_cpu", "cpu_ser")]
                cs_rows = [row for row in recent_rows if row[1] == "cusolver_linalg"]
                sy_rows = [row for row in recent_rows if row[1] == "cuda_host_sync"]
                win_py_pct = 100.0 * float(len(py_rows)) / float(win_samples)
                win_cusolver_pct = 100.0 * float(len(cs_rows)) / float(win_samples)
                win_sync_pct = 100.0 * float(len(sy_rows)) / float(win_samples)
                culprit_counts: Counter[str] = Counter()
                for row in py_rows:
                    cref = row[2] if len(row) >= 3 else ""
                    if cref and cref not in ("<external>:torch_ops", "<external>:io_wait"):
                        culprit_counts[cref] += 1
                if culprit_counts:
                    win_culprit = culprit_counts.most_common(1)[0][0]
                cs_counts = Counter(row[2] for row in cs_rows if len(row) >= 3 and row[2])
                if cs_counts:
                    win_cusolver_culprit = cs_counts.most_common(1)[0][0]
                sy_counts = Counter(row[2] for row in sy_rows if len(row) >= 3 and row[2])
                if sy_counts:
                    win_sync_culprit = sy_counts.most_common(1)[0][0]
            cutoff_g = now - 60.0
            recent_g = [u for ts, u in self._recent_gpu_util if ts >= cutoff_g]
            if len(recent_g) >= 3:
                win_gpu_util = sum(recent_g) / float(len(recent_g))

        bp = snap.get("buckets_pct") or {}
        eff_samples = win_samples if win_py_pct is not None else samples
        gpu_tel = snap.get("gpu_telemetry") or {}
        cum_gpu_util = (gpu_tel.get("gpu_util_pct") or {}).get("mean")
        eff_gpu_util = win_gpu_util if win_gpu_util is not None else (
            float(cum_gpu_util) if cum_gpu_util is not None else None
        )
        gpu_note = f", gpu_util={eff_gpu_util:.0f}%" if eff_gpu_util is not None else ""

        # 1) Dedicated cuSOLVER small-batch stall alert (never misattributed as PYTHON_OVERHEAD)
        cusolver_pct = win_cusolver_pct if win_cusolver_pct is not None else float(bp.get("cusolver_linalg", 0.0))
        if cusolver_pct >= min(25.0, thresh_pct):
            if self._cusolver_alert_ts == 0.0 or (now - self._cusolver_alert_ts) >= self._py_overhead_alert_cooldown_s:
                top_funcs = snap.get("top_funcs") or []
                cs_cand = next((f for f in top_funcs if str(f.get("via") or "") == "cusolver_linalg"), None)
                cs_culprit = _short_func_label(
                    win_cusolver_culprit
                    or (str(cs_cand.get("hot_line") or cs_cand.get("func") or "?") if cs_cand else "?")
                )
                self._cusolver_alert_ts = now
                msg = (
                    f"[ALERT][CUSOLVER_SMALL_BATCH_STALL] job={self.job_name} cusolver_linalg={cusolver_pct:.1f}% "
                    f"(elapsed={elapsed_s:.0f}s, samples={eff_samples}{gpu_note}, top={cs_culprit})! "
                    f"Use `velarun.worker.linalg.batched_gram_svdvals` / `batched_top_r_left_singular` to avoid GPU cuSOLVER stalls."
                )
                self.alerts_emitted.append(msg)
                print(msg, flush=True)
                return msg

        # 2) Dedicated CUDA host-sync stall alert
        sync_pct = win_sync_pct if win_sync_pct is not None else float(bp.get("cuda_host_sync", 0.0))
        if sync_pct >= thresh_pct:
            top_funcs = snap.get("top_funcs") or []
            sy_cand = next((f for f in top_funcs if str(f.get("via") or "") == "cuda_host_sync"), None)
            sy_culprit = _short_func_label(
                win_sync_culprit
                or (str(sy_cand.get("hot_line") or sy_cand.get("func") or "?") if sy_cand else "?")
            )
            if not _is_healthy_gpu_async_wait(eff_gpu_util, sy_culprit):
                if self._cuda_sync_alert_ts == 0.0 or (now - self._cuda_sync_alert_ts) >= self._py_overhead_alert_cooldown_s:
                    self._cuda_sync_alert_ts = now
                    msg = (
                        f"[ALERT][CUDA_HOST_SYNC] job={self.job_name} cuda_host_sync={sync_pct:.1f}% >= {thresh_pct:.0f}% "
                        f"(elapsed={elapsed_s:.0f}s, samples={eff_samples}{gpu_note}, top={sy_culprit})! "
                        f"Eliminate per-step `.item()`/`.tolist()`/`.cpu()`/`cuda.synchronize()` host stalls inside GPU loops."
                    )
                    self.alerts_emitted.append(msg)
                    print(msg, flush=True)
                    return msg

        if win_py_pct is not None:
            py_pct = win_py_pct
        else:
            py_pct = (
                float(bp.get("pure_python", 0.0))
                + float(bp.get("numpy_cpu", 0.0))
                + float(bp.get("cpu_ser", 0.0))
            )
        if py_pct < thresh_pct:
            return None

        # If the GPU is actively saturated (>=75% recent util), Python is NOT stalling GPU compute
        # (often C-level torch/CUDAGraph calls that don't push a Python frame inside torch/).
        if eff_gpu_util is not None and eff_gpu_util >= 75.0:
            return None
        if self._py_overhead_alert_ts > 0.0 and (now - self._py_overhead_alert_ts) < self._py_overhead_alert_cooldown_s:
            return None

        if win_culprit is not None:
            culprit = _short_func_label(win_culprit)
        else:
            top_funcs = snap.get("top_funcs") or []
            py_cand = next(
                (
                    f
                    for f in top_funcs
                    if str(f.get("func") or "") not in ("<external>:torch_ops", "<external>:io_wait")
                    and str(f.get("via") or "pure_python") in ("pure_python", "numpy_cpu", "cpu_ser")
                ),
                None,
            )
            if py_cand is None:
                return None
            culprit = _short_func_label(str(py_cand.get("hot_line") or py_cand.get("func") or "?"))
        if _looks_startup_load(culprit):
            return None

        self._py_overhead_alert_ts = now
        msg = (
            f"[ALERT][PYTHON_OVERHEAD] job={self.job_name} py+np+ser={py_pct:.1f}% >= {thresh_pct:.0f}% "
            f"(elapsed={elapsed_s:.0f}s, samples={eff_samples}{gpu_note}, top={culprit})! "
            f"GPU job may be stalled by CPU Python loop, Dynamo recompile, or per-step host sync."
        )
        self.alerts_emitted.append(msg)
        print(msg, flush=True)
        return msg

    def flush(self, *, finished: bool = False) -> dict[str, Any] | None:
        try:
            snap = self.build_snapshot(finished=finished)
            _atomic_write_json(self.out_path, snap)
            self._last_flush = time.time()
            self._maybe_emit_python_overhead_alert(snap)
            return snap
        except Exception:
            return None

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.sample_once()
                now = time.time()
                if self.is_gpu and (now - self._last_gpu_tel) >= self.gpu_tel_interval_s:
                    self._last_gpu_tel = now
                    self.sample_gpu_telemetry_once()
                if (now - self._last_flush) >= self.flush_s:
                    self.flush(finished=False)
            except Exception:
                pass

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="vr-autoprof", daemon=True)
        self._thread.start()

    def stop_and_flush(self) -> dict[str, Any] | None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            try:
                t.join(timeout=1.0)
            except Exception:
                pass
        if not self._startup_done and self.is_gpu:
            try:
                self.mark_startup_done("exit", emit=True)
            except Exception:
                pass
        if self.is_gpu and not self._gpu_vram_gb:
            try:
                self.sample_gpu_telemetry_once()
            except Exception:
                pass
        snap = self.flush(finished=True)
        if snap and (float(snap.get("elapsed_s", 0.0)) >= 5.0 or snap.get("anomalies")):
            try:
                print(
                    f"[autoprof] job={self.job_name} elapsed={snap['elapsed_s']:.1f}s "
                    f"samples={snap['samples']} {snap['compact_line']}",
                    flush=True,
                )
                for an in snap.get("anomalies") or []:
                    msg = f"[autoprof][{an['severity']}] {an['kind']}: {an['summary']}"
                    sev = str(an.get("severity") or "").upper()
                    try:
                        from velarun.logging import runlog as _rl

                        if sev in ("WARN", "P1"):
                            msg = _rl.paint(msg, "orange_red")
                        elif sev in ("ERR", "ERROR", "P0"):
                            msg = _rl.paint(msg, "bold_red")
                    except Exception:
                        pass
                    print(msg, flush=True)
            except Exception:
                pass
        return snap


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


# `_env_any` imported from `velarun._primitives`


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


_ANSI_STRIP_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def parse_step_hb_phases(log_path: str) -> list[dict[str, Any]]:
    """Extract per-phase durations and speeds from `[step-hb]` lines in a job log."""
    if not os.path.isfile(log_path):
        return []
    phase_stats: dict[str, dict[str, Any]] = {}
    phase_order: list[str] = []
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "[step-hb]" not in line:
                    continue
                clean = _ANSI_STRIP_RE.sub("", line) if "\x1b[" in line else line
                m = _STEP_HB_PARSE_RE.search(clean)
                if not m:
                    continue
                phase = m.group(1)
                done = int(m.group(2)) if m.group(2) else 0
                total = int(m.group(3)) if m.group(3) else 0
                spd = float(m.group(4)) if m.group(4) else 0.0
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
        # On resumed runs (where `done_first` starts near historical progress, e.g. 951/1000),
        # measure only the items processed in THIS session (`d_max - d_first` when `d_first > 1`
        # and progress advanced, else `d_max`) multiplied by steady-state `spd_last` — preventing
        # `951 * early_outlier_spd` from fabricating 3,000-minute bogus estimates!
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


TicketRule = Callable[[dict[str, Any]], list[dict[str, Any]]]


def build_perf_tickets(
    probe_payload: dict[str, Any],
    *,
    extra_rules: Sequence[TicketRule] | None = None,
    dedup_anomalies: bool = False,
) -> PerfTicketReportDict:
    """Derive deterministic, machine-readable optimization tickets from a run's `perf_probe.json`.

    Domain projects can pass custom `extra_rules` (`fn(job_entry) -> list[ticket_dict]`)
    for workload-specific fast-path or kernel checks.
    """
    tickets: list[dict[str, Any]] = []
    jobs = list(probe_payload.get("jobs") or [])

    for j in jobs:
        job = str(j.get("job") or "unknown")
        is_gpu = bool(j.get("is_gpu", True))
        elapsed_s = float(j.get("elapsed_s", 0.0))
        samples = int(j.get("samples", 0))
        has_compliance_anomaly = any(
            str(an.get("kind") or "")
            in (
                "RESUME_OR_HEARTBEAT_DISABLED",
                "FORCED_EAGER_MODE",
                "SERIAL_PREFETCH_WAIT",
                "ENGINE_BYPASSED",
                "CELERIS_PARITY_FAILED",
                "CELERIS_RUNTIME_ALERT",
                "CELERIS_GRAPH_DOWNGRADED",
                "SLOW_KERNEL_FALLBACK",
            )
            for an in (j.get("anomalies") or ())
        )
        if (not has_compliance_anomaly) and (not is_gpu or elapsed_s < 30.0 or samples < 20):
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
        _gpu_tel_j = j.get("gpu_telemetry")
        _gpu_mean_j: float | None = None
        if isinstance(_gpu_tel_j, dict):
            _gu_j = _gpu_tel_j.get("gpu_util_pct")
            if isinstance(_gu_j, dict) and _gu_j.get("mean") is not None:
                _gpu_mean_j = float(_gu_j["mean"])
        for an in j.get("anomalies") or []:
            sev = str(an.get("severity") or "").upper()
            if sev == "INFO":
                continue
            kind = str(an.get("kind") or "ANOMALY")
            if kind == "CUDA_HOST_SYNC" and _is_healthy_gpu_async_wait(_gpu_mean_j, str(an.get("target") or "")):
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
            if kind == "SLOW_KERNEL_FALLBACK":
                pkgs = an.get("missing_packages") or []
                pkg_s = " ".join(str(p) for p in pkgs) if pkgs else "flash-linear-attention causal-conv1d"
                default_action = (
                    f"Install optimized CUDA/Triton kernels (`pip install {pkg_s}`) to eliminate 5x-10x PyTorch reference fallback slowdown and VRAM blowup."
                )
            elif kind == "CELERIS_PARITY_FAILED":
                default_action = (
                    "Investigate Celeris numerical parity failure immediately before trusting any benchmark scores; "
                    "re-run local HF vs Celeris parity gate with identical dtype/kernel stack."
                )
            elif kind == "CELERIS_RUNTIME_ALERT":
                default_action = (
                    "Inspect `metrics.celeris.alerts` in the profile JSON and resolve the flagged engine/cache/graph alert."
                )
            elif kind == "CUSOLVER_LINALG_STALL":
                default_action = (
                    "Replace GPU small-batch `torch.linalg.svd`/`svdvals`/`eigh`/`eigvalsh` calls with "
                    "`velarun.worker.linalg.batched_gram_svdvals` or `batched_top_r_left_singular` (GPU Gram + CPU LAPACK, ~16x faster & zero cuSOLVER workspace OOM)."
                )
            elif kind == "CUDA_HOST_SYNC":
                default_action = (
                    "Remove per-step `.item()`/`.tolist()`/`.cpu()`/`.numpy()`/`cuda.synchronize()` calls from inner GPU loops; "
                    "accumulate tensors on GPU and transfer once at batch/wave boundaries."
                )
            elif kind == "ENGINE_BYPASSED":
                default_action = (
                    "Route batch generation through `Celeris` / `ContinuousBatchDecoder` instead of raw `model.generate(...)` or static batch loops."
                )
            elif kind == "RESUME_OR_HEARTBEAT_DISABLED":
                default_action = (
                    "Keep `item_resume=True` and `partial_heartbeat=True` enabled by default unless the user explicitly approved disabling them."
                )
            elif kind == "FORCED_EAGER_MODE":
                default_action = (
                    "Remove hardcoded `perf_mode='eager'` and let Celeris auto-negotiate `full`/`piecewise` (or document `# celeris-allow: <reason>`)."
                )
            elif kind == "SERIAL_PREFETCH_WAIT":
                default_action = (
                    "Register upcoming models & datasets in `AsyncAssetPool` (`pool.plan(...)`) so I/O and preprocessing fold behind previous GPU compute."
                )
            elif kind in ("GPU_UNDERUTILIZED", "VRAM_HEADROOM_UNDERUSED"):
                default_action = (
                    "Increase batch size / enable ContinuousBatchDecoder + PagedRadixBackend + AsyncPrefillPipeline to saturate GPU compute/bandwidth."
                )
            elif kind == "OOM_THRASHING":
                default_action = (
                    "Switch variable-length evaluation from fixed item batch size B to token-budget batching (Celeris TokenBudgetBatcher) or tighten hot_ctrl ceiling."
                )
            elif kind == "CELERIS_GRAPH_DOWNGRADED":
                default_action = (
                    "Inspect Celeris downgrade reason (hook/mask/shape mismatch) and resolve dynamic control flow or capture boundary."
                )
            else:
                default_action = (
                    "Inspect hotspot function/phase; remove redundant host syncs, copies, or Python loops without changing math."
                )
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
                "suggested_action": str(an.get("suggested_action") or default_action),
                "guardrails": list(_DEFAULT_GUARDRAILS),
            })

        # Direct GPU-Underutilized guard inside build_perf_tickets() (closes Gate-8 blind spot where
        # gpu_util_pct.mean < 50% over >= 120s even when py_pct < 30% or vram_frac >= 0.70!)
        job_ticket_codes = {t["code"] for t in tickets if t.get("job") == job}
        gpu_tel = j.get("gpu_telemetry")
        if is_gpu and elapsed_s >= 120.0 and isinstance(gpu_tel, dict) and "GPU_UNDERUTILIZED" not in job_ticket_codes:
            gpu_u = gpu_tel.get("gpu_util_pct") or {}
            if gpu_u and "mean" in gpu_u:
                gpu_mean = float(gpu_u["mean"])
                top0_ref = str(((j.get("top_funcs") or [{}])[0]).get("hot_line") or job)
                io_pct = float(buckets.get("io_wait", 0.0))
                has_startup = any(str(an.get("kind") or "") == "STARTUP_LOAD_DOMINATED" for an in (j.get("anomalies") or ()))
                dl_io_dom = io_pct >= 40.0 and _looks_startup_load(top0_ref)
                if gpu_mean < 50.0 and not has_startup and not dl_io_dom:
                    mem_u = gpu_tel.get("mem_util_pct") or {}
                    vram_u = gpu_tel.get("vram_used_gb") or {}
                    vram_tot = float(gpu_tel.get("vram_total_gb") or 0.0)
                    mem_mean = float(mem_u.get("mean", 0.0)) if mem_u else 0.0
                    vram_max = float(vram_u.get("max", 0.0)) if vram_u else 0.0
                    vram_frac = (vram_max / vram_tot) if vram_tot > 0 else 0.0
                    est_idle = round(elapsed_s * max(0.0, 1.0 - gpu_mean / 100.0), 1)
                    tickets.append({
                        "id": f"{job}:GPU_UNDERUTILIZED",
                        "priority": "P1",
                        "code": "GPU_UNDERUTILIZED",
                        "job": job,
                        "impact_pct": round(100.0 - gpu_mean, 1),
                        "est_s": est_idle,
                        "source_refs": [top0_ref] if top0_ref else [],
                        "summary": (
                            f"GPU underutilized: gpu_util={gpu_mean:.1f}%, mem_bw={mem_mean:.1f}%, "
                            f"vram_max={vram_max:.1f}/{vram_tot:.1f}GB ({vram_frac * 100:.0f}%) over {elapsed_s / 60.0:.1f}m"
                        ),
                        "evidence": {
                            "kind": "GPU_UNDERUTILIZED",
                            "gpu_util_mean_pct": round(gpu_mean, 1),
                            "mem_bw_mean_pct": round(mem_mean, 1),
                            "vram_max_gb": round(vram_max, 2),
                            "vram_total_gb": round(vram_tot, 1),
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
            mem_u = gpu_tel.get("mem_util_pct") or {}
            vram_u = gpu_tel.get("vram_used_gb") or {}
            vram_tot = float(gpu_tel.get("vram_total_gb") or 0.0)
            gpu_mean = float(gpu_u.get("mean", 100.0)) if gpu_u else 100.0
            mem_mean = float(mem_u.get("mean", 100.0)) if mem_u else 100.0
            vram_max = float(vram_u.get("max", vram_tot)) if vram_u else vram_tot
            vram_frac = (vram_max / vram_tot) if vram_tot > 0 else 1.0
            top0_ref = (data.get("top_funcs") or [{}])[0].get("hot_line") or job

            # Downgrade pure-GPU DOMINANT_HOTSPOT noise when hardware utilization/VRAM is already saturated.
            if (gpu_u and gpu_mean >= 70.0) or (vram_tot > 0 and vram_frac >= 0.75):
                for an in anomalies:
                    if an.get("kind") == "DOMINANT_HOTSPOT" and (
                        an.get("via") == "torch_ops" or "via torch_ops" in str(an.get("summary") or "")
                    ):
                        an["severity"] = "INFO"

            # Downgrade coalesced/saturated CUDA_HOST_SYNC wait noise when GPU util is healthy.
            if gpu_u:
                for an in anomalies:
                    if an.get("kind") == "CUDA_HOST_SYNC" and _is_healthy_gpu_async_wait(
                        gpu_mean, str(an.get("target") or "")
                    ):
                        an["severity"] = "INFO"

            if elapsed_s >= 120.0 and (gpu_u or vram_u):
                io_wait_pct = float(buckets_pct.get("io_wait", 0.0))
                has_startup_an = any(str(an.get("kind") or "") == "STARTUP_LOAD_DOMINATED" for an in anomalies)
                dl_dominated = io_wait_pct >= 40.0 and _looks_startup_load(str(top0_ref))
                if gpu_u and gpu_mean < 50.0 and not has_startup_an and not dl_dominated:
                    anomalies.append({
                        "kind": "GPU_UNDERUTILIZED",
                        "severity": "HIGH",
                        "target": str(top0_ref),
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
                    })
                elif vram_tot > 0 and vram_frac < 0.55 and gpu_mean < 60.0 and elapsed_s >= 180.0:
                    anomalies.append({
                        "kind": "VRAM_HEADROOM_UNDERUSED",
                        "severity": "WARN",
                        "target": str(top0_ref),
                        "pct": round((1.0 - vram_frac) * 100.0, 1),
                        "est_s": round(elapsed_s * max(0.0, 0.60 - gpu_mean / 100.0), 1),
                        "gpu_util_mean_pct": round(gpu_mean, 1),
                        "vram_max_gb": round(vram_max, 2),
                        "vram_total_gb": round(vram_tot, 1),
                        "summary": (
                            f"Large idle VRAM headroom: vram_max={vram_max:.1f}/{vram_tot:.1f}GB ({vram_frac * 100:.0f}%), "
                            f"gpu_util={gpu_mean:.1f}% (candidate for larger batch size / continuous batching)"
                        ),
                    })

            sched_tel = gpu_tel.get("scheduler")
            if isinstance(sched_tel, dict):
                sched_oom_cnt = int(sched_tel.get("oom_count") or 0)

        tot_oom_cnt = max(sched_oom_cnt, int(log_sigs.get("log_oom_events") or 0))
        if is_gpu and tot_oom_cnt >= 3:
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

        # Runtime anti-bypass & resilience compliance checks (resume / heartbeat / prefetch)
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
        if phase_total_s >= 120.0 and len(phases) >= 2:
            slowest = max(phases, key=lambda x: float(x["est_phase_s"]))
            share = 100.0 * float(slowest["est_phase_s"]) / phase_total_s
            phase_thresh = 85.0 if (is_gpu and torch_pct >= 95.0) else 70.0
            if share >= phase_thresh and float(slowest["est_phase_s"]) >= 120.0:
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


if __name__ == "__main__":
    raise SystemExit(main())
