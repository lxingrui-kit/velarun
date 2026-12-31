"""Low-frequency statistical call-stack & GPU hardware sampler (`AutoProfSampler`)."""
from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
import linecache
import os
import re
import subprocess
import sys
import threading
import time
from typing import Any

from velarun._primitives import atomic_write_json as _atomic_write_json
from velarun.profiler.analyzer import (
    _is_healthy_gpu_async_wait,
    _is_healthy_gpu_for_python_overhead,
    _looks_startup_load,
    _short_func_label,
    detect_profile_anomalies,
)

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


def _norm_path(p: str) -> str:
    try:
        return os.path.normcase(os.path.realpath(p))
    except OSError:
        return os.path.normcase(os.path.abspath(p))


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
        or rel_posix.endswith("profiler/sampler.py")
        or "/profiler/hook/" in rel_posix
        or rel_posix.endswith("/autoprof.py")
        or rel_posix == "autoprof.py"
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
        target_idx = int(first) if first.isdigit() else None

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
    prev_am = str(prev.get("active_mode") or "").strip().lower()
    new_am = str(new.get("active_mode") or "").strip().lower()
    if prev_am in _GRAPH_MODE_RANK and new_am in _GRAPH_MODE_RANK:
        merged["active_mode"] = prev_am if _GRAPH_MODE_RANK[prev_am] <= _GRAPH_MODE_RANK[new_am] else new_am
    elif new_am:
        merged["active_mode"] = new_am
    elif prev_am:
        merged["active_mode"] = prev_am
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
                        elif len(combined) < 64:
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

    @staticmethod
    def _is_unsafe_cross_thread_frame_walk(main_ident: int | None) -> bool:
        """Guard against CPython 3.11 cross-thread `_PyInterpreterFrame` `f_back` segfaults (0xC0000005).

        CPython 3.11 lazily materializes `PyFrameObject` wrappers pointing into another thread's
        live C evaluation stack; walking `cur.f_back` from a background thread while the main
        thread runs high-frequency C/Triton extensions can dereference a popped frame pointer.
        Fixed in CPython 3.12+. Same-thread calls remain safe on all versions.
        """
        if sys.version_info[:2] != (3, 11):
            return False
        if threading.get_ident() == main_ident:
            return False
        return os.environ.get("VR_AUTOPROF_ALLOW_PY311_STACK", "").strip().lower() not in ("1", "true", "yes")

    def sample_once(self) -> bool:
        """Capture one call-stack snapshot of the main thread."""
        if self._is_unsafe_cross_thread_frame_walk(self._main_ident):
            return False
        frames = sys._current_frames()
        frame = frames.get(self._main_ident)
        if frame is None:
            del frames
            return False

        # Snapshot lightweight `(code, lineno, f_globals)` tuples with ZERO disk I/O
        # and immediately release all live `PyFrameObject` references before classifying.
        raw_frames: list[tuple[Any, int, Any]] = []
        cur = frame
        depth = 0
        while cur is not None and depth < 128:
            raw_frames.append((cur.f_code, int(cur.f_lineno), cur.f_globals))
            cur = cur.f_back
            depth += 1
        del frames, frame, cur

        leaf_bucket: str | None = None
        leaf_ext_label: str | None = None
        gc_leaf_hit: bool = False
        innermost_proj: tuple[str, int] | None = None
        innermost_proj_raw: tuple[str, int] | None = None
        seen_proj_funcs: set[str] = set()

        code_cache = self._code_cache
        for code, lineno, f_globals in raw_frames:
            cached = code_cache.get(code)
            if cached is None:
                fname = code.co_filename
                fn_name = code.co_name
                rel = self._rel_repo_path(fname)
                if rel is not None:
                    cached = (f"{rel}:{fn_name}", "")
                else:
                    mod_name = str(f_globals.get("__name__", "")) if f_globals else ""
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
                    innermost_proj = (fkey_cached, lineno)
                    innermost_proj_raw = (code.co_filename, lineno)
                seen_proj_funcs.add(fkey_cached)
            else:
                ext_bucket, _, ext_lbl = ext_meta.partition("\t")
                if leaf_ext_label is None and ext_lbl and not ext_lbl.startswith(("threading:", "selectors:", "queue:")):
                    if not gc_leaf_hit:
                        src_ln = linecache.getline(code.co_filename, lineno)
                        if "gc.collect(" in src_ln:
                            gc_leaf_hit = True
                            ext_lbl = f"{ext_lbl}[gc.collect]"
                    leaf_ext_label = ext_lbl
                if leaf_bucket is None and ext_bucket != "pure_python":
                    leaf_bucket = ext_bucket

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

        gpu_util_mean_snap: float | None = None
        if isinstance(gpu_tel_copy, dict):
            gu_d = gpu_tel_copy.get("gpu_util_pct")
            if isinstance(gu_d, dict) and gu_d.get("mean") is not None:
                gpu_util_mean_snap = float(gu_d["mean"])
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
                gpu_util_mean=gpu_util_mean_snap,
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
        if _is_healthy_gpu_for_python_overhead(eff_gpu_util, culprit):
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


__all__ = [
    "AutoProfSampler",
    "_ALL_BUCKETS",
    "_classify_external_bucket",
    "_classify_source_line",
    "_is_ignored_internal",
    "_merge_celeris_metrics",
    "_norm_path",
    "_pct_summary_local",
    "_query_visible_gpu_telemetry",
]
