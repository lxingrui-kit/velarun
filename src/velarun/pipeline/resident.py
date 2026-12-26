"""Persistent GPU Resident Chain Runner: zero-cold-start hot task switching + RAII async prefetch.

Executes an ordered sequence of tasks inside a SINGLE long-lived GPU worker process:
  - **Same-model hot switching (~0.0s)**: consecutive tasks sharing `model_id` reuse the live
    model weights, tokenizer, user-populated per-model `extras` caches, and any inference engine
    compiled/fused state (e.g. `celeris` Liger RMSNorm wrappers, piecewise Inductor graphs,
    per-model parity caches) with ZERO model reload or Python process restart.
  - **Cross-stage RAII background prefetching**: uses `AsyncStagePrefetcher` (backed by
    liveness-aware `AsyncAssetPool`) to overlap upcoming model downloads and dataset preparation
    with active GPU execution. Passing a shared `dataset_key` across tasks deduplicates dataset
    loading automatically and evicts each asset immediately after its last consumer releases it.
  - **Smallest-Model-First scheduling & I/O-deconflicted prefetch**: optional `order_policy="smallest_first"`
    orders model groups smallest-first so large model downloads fold behind small model compute, while
    `defer_next_model_until_loaded=True` holds Model #2+ downloads until Model #1 finishes loading.
  - **Host-RAM Async Double-Buffering**: optional `cpu_model_loader` preloads the next model into
    Host CPU RAM on large-RAM VMs (`host_avail_ram_gb()`) while the current model runs on GPU.
  - **Deterministic zero-leak model teardown & per-task fault isolation**: switching models detaches
    GPU parameter/buffer storage, clears Celeris/Accelerate/cuBLAS/cuFFT workspaces, reports live
    post-unload VRAM, and clears traceback frames on isolated task failures.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import inspect
import os
from pathlib import Path
import re
import threading
import time
import traceback
from typing import Any, Callable, Literal, Sequence

from velarun.logging import runlog as _rl
from velarun.pipeline.isolation import (
    TaintedWorkerExit,
    TaskAuditReport,
    TaskIsolationPolicy,
    TaskSandbox,
    _cuda_allocated_gb,
)
from velarun.pipeline.prefetch import AsyncStagePrefetcher, StagePrefetchSpec
from velarun.worker.torch_guard import clear_cuda, process_rss_gb, reset_sdpa_guard_state, trim_host_heap

_DBLBUF_WARMUP_LOCK = threading.Lock()
_ACTIVE_DBLBUF_GATE: threading.Event | None = None


def _atomic_print(msg: str) -> None:
    """Thread-safe single-write line print preventing mid-line interleaving with `[prefetch]` threads."""
    _rl.atomic_print(msg)


def notify_resident_compute_active() -> None:
    """Signal that the active resident GPU model finished Triton JIT / first-step warmup.

    Called by `celeris` immediately after its first decode step completes so any deferred
    Host-RAM double-buffering thread wakes up with zero CPU/GIL contention during cold JIT!
    """
    with _DBLBUF_WARMUP_LOCK:
        gate = _ACTIVE_DBLBUF_GATE
    if gate is not None:
        gate.set()


def _is_cuda_model(model_obj: Any) -> bool:
    """Return True iff `model_obj` looks like a live CUDA `nn.Module` (skips warmup wait in CPU mocks)."""
    params_fn = getattr(model_obj, "parameters", None)
    if not callable(params_fn):
        return False
    try:
        for p in params_fn():
            if getattr(p, "is_cuda", False):
                return True
            return False
    except Exception:
        return False
    return False


def _host_avail_ram_gb() -> float | None:
    try:
        from velarun.scheduler.gpu import host_avail_ram_gb

        return host_avail_ram_gb()
    except Exception:
        return None

_MOE_PARAMS_RE = re.compile(r"(?<![a-zA-Z0-9])(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z0-9])")
_PARAM_TAG_RE = re.compile(r"(?<![a-zA-Z0-9])(\d+(?:\.\d+)?)\s*([bBmM])(?![a-zA-Z0-9])")
_TIER_PARAMS_B: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"(?<![a-zA-Z0-9])(nano|tiny)(?![a-zA-Z0-9])", re.IGNORECASE), 1.5),
    (re.compile(r"(?<![a-zA-Z0-9])micro(?![a-zA-Z0-9])", re.IGNORECASE), 3.0),
    (re.compile(r"(?<![a-zA-Z0-9])mini(?![a-zA-Z0-9])", re.IGNORECASE), 3.8),
    (re.compile(r"(?<![a-zA-Z0-9])small(?![a-zA-Z0-9])", re.IGNORECASE), 8.0),
    (re.compile(r"(?<![a-zA-Z0-9])medium(?![a-zA-Z0-9])", re.IGNORECASE), 14.0),
    (re.compile(r"(?<![a-zA-Z0-9])large(?![a-zA-Z0-9])", re.IGNORECASE), 32.0),
)
_QUANT_4BIT_RE = re.compile(r"(?<![a-zA-Z0-9])(4bit|int4|nf4|awq|gptq|q4)(?![a-zA-Z0-9])", re.IGNORECASE)
_QUANT_8BIT_RE = re.compile(r"(?<![a-zA-Z0-9])(fp8|8bit|int8|q8)(?![a-zA-Z0-9])", re.IGNORECASE)


def _dir_weight_bytes(path: str) -> int:
    if not path or not os.path.isdir(path):
        return 0
    weight_bytes = 0
    all_bytes = 0
    try:
        for entry in os.scandir(path):
            if not entry.is_file():
                continue
            try:
                sz = int(entry.stat().st_size)
            except OSError:
                continue
            all_bytes += sz
            if entry.name.endswith((".safetensors", ".bin", ".pt", ".pth")):
                weight_bytes += sz
    except OSError:
        return 0
    return weight_bytes if weight_bytes > 0 else all_bytes


def estimate_model_size_gb(model_id: str, *, local_path: str | None = None) -> float | None:
    """Estimate a model's on-disk weight footprint in GiB (local snapshot first, then fast name heuristic).

    Returns `None` for opaque/unrecognized identifiers with no local files so callers can preserve
    original ordering on ties or apply safe RAM defaults.
    """
    for cand_dir in (local_path, model_id):
        if cand_dir and os.path.isdir(cand_dir):
            b = _dir_weight_bytes(cand_dir)
            if b > 0:
                return round(b / float(1024**3), 3)

    mid = str(model_id or "").strip()
    if mid and "/" in mid and not os.path.isdir(mid):
        try:
            from velarun.models.download import cached_snapshot

            snap = cached_snapshot(mid)
            if snap:
                b = _dir_weight_bytes(snap)
                if b > 0:
                    return round(b / float(1024**3), 3)
        except Exception:
            pass

    if not mid:
        return None

    params_b: float | None = None
    m_moe = _MOE_PARAMS_RE.search(mid)
    if m_moe:
        params_b = float(m_moe.group(1)) * float(m_moe.group(2))
    else:
        m_tag = _PARAM_TAG_RE.search(mid)
        if m_tag:
            val = float(m_tag.group(1))
            unit = m_tag.group(2).lower()
            params_b = val if unit == "b" else (val / 1000.0)
        else:
            for pat, est_b in _TIER_PARAMS_B:
                if pat.search(mid):
                    params_b = est_b
                    break
    if params_b is None:
        return None
    if _QUANT_4BIT_RE.search(mid):
        bpp = 0.6
    elif _QUANT_8BIT_RE.search(mid):
        bpp = 1.1
    else:
        bpp = 2.0
    return round(params_b * bpp, 3)


def _reorder_tasks_smallest_first(tasks: Sequence[ResidentTaskSpec]) -> list[ResidentTaskSpec]:
    """Group tasks by `model_id` (preserving intra-group order) and sort groups by size ascending."""
    groups: dict[str, list[ResidentTaskSpec]] = {}
    first_idx: dict[str, int] = {}
    for i, t in enumerate(tasks):
        if t.model_id not in groups:
            groups[t.model_id] = []
            first_idx[t.model_id] = i
        groups[t.model_id].append(t)

    def _sort_key(mid: str) -> tuple[float, int]:
        est = estimate_model_size_gb(mid)
        return (est if est is not None else float("inf"), first_idx[mid])

    ordered: list[ResidentTaskSpec] = []
    for mid in sorted(groups.keys(), key=_sort_key):
        ordered.extend(groups[mid])
    return ordered


def _accepts_kwarg(fn: Callable[..., Any], kw_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kw_name:
            return True
    return False


def _move_obj_to_cuda(obj: Any) -> Any:
    """Best-effort move a preloaded CPU model object (or context/tuple) onto CUDA non-blocking."""
    try:
        import torch  # type: ignore[import-not-found]

        use_cuda = bool(torch.cuda.is_available())
    except Exception:
        use_cuda = False
    if not use_cuda:
        return obj

    def _to_cuda(m: Any) -> Any:
        to_fn = getattr(m, "to", None)
        if not callable(to_fn):
            return m
        try:
            return to_fn("cuda", non_blocking=True)
        except TypeError:
            return to_fn("cuda")

    if isinstance(obj, ResidentModelContext):
        obj.model = _to_cuda(obj.model)
        return obj
    if isinstance(obj, tuple) and len(obj) >= 2:
        return (_to_cuda(obj[0]), *obj[1:])
    return _to_cuda(obj)


def _clear_exception_frames(exc: BaseException | None) -> None:
    """Recursively clear traceback frames across an exception and its `__cause__`/`__context__` chain."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc] if exc is not None else []
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        tb = getattr(cur, "__traceback__", None)
        if tb is not None:
            try:
                traceback.clear_frames(tb)
            except Exception:
                pass
            try:
                cur.__traceback__ = None
            except Exception:
                pass
        cause = getattr(cur, "__cause__", None)
        context = getattr(cur, "__context__", None)
        if isinstance(cause, BaseException):
            stack.append(cause)
        if isinstance(context, BaseException):
            stack.append(context)
        sub_excs = getattr(cur, "exceptions", None)
        if isinstance(sub_excs, (tuple, list)):
            for se in sub_excs:
                if isinstance(se, BaseException):
                    stack.append(se)
        try:
            cur.__cause__ = None
        except Exception:
            pass
        try:
            cur.__context__ = None
        except Exception:
            pass


def _diagnose_cuda_leaks(torch_mod: Any, *, top_k: int = 3) -> list[str]:
    """Return compact descriptions of top-k remaining CUDA tensors and their referrer types.

    Sorts CUDA tensors by size FIRST and only invokes `gc.get_referrers()` on the top-k tensors
    (O(k) instead of O(N_tensors) full-heap scans, preventing multi-minute Python CPU stalls).
    """
    candidates: list[tuple[int, Any]] = []
    objs = gc.get_objects()
    top_entries: list[tuple[int, Any]] = []
    out: list[str] = []
    try:
        tensor_cls = torch_mod.Tensor
        for obj in objs:
            try:
                if not issubclass(type(obj), tensor_cls):
                    continue
                if not getattr(obj, "is_cuda", False):
                    continue
                nbytes = int(obj.numel()) * int(obj.element_size())
                if nbytes <= 0:
                    continue
                candidates.append((nbytes, obj))
            except Exception:
                continue
        candidates.sort(key=lambda x: x[0], reverse=True)
        top_entries = candidates[: max(0, int(top_k))]
        top_ids = {id(o) for _, o in top_entries}
        view_holders: set[int] = set()
        for _, other in candidates:
            try:
                base_t = getattr(other, "_base", None)
                if base_t is not None and id(base_t) in top_ids:
                    view_holders.add(id(base_t))
            except Exception:
                continue
        skip_ids = {id(objs), id(candidates), id(top_entries)}
        for nbytes, obj in top_entries:
            try:
                shape_s = str(tuple(obj.shape))
                dtype_s = str(obj.dtype).replace("torch.", "")
                refs = gc.get_referrers(obj)
                ref_types: list[str] = []
                for r in refs:
                    if id(r) in skip_ids or (isinstance(r, tuple) and len(r) == 2 and r[1] is obj):
                        continue
                    tn = type(r).__name__
                    if tn == "frame":
                        continue
                    if tn not in ref_types:
                        ref_types.append(tn)
                    if len(ref_types) >= 4:
                        break
                del refs
                if not ref_types and id(obj) in view_holders:
                    ref_types.append("view._base")
                out.append(
                    f"shape={shape_s} dtype={dtype_s} size={nbytes / float(1024**2):.1f}MiB refs={ref_types}"
                )
            except Exception:
                continue
    finally:
        top_entries.clear()
        candidates.clear()
        del objs
    return out


class _CpuDoubleBuffer:
    """Single-worker daemon preloader overlapping next-model Host-RAM read with GPU compute."""

    def __init__(
        self,
        *,
        loader: Callable[[str, str | None], Any] | None,
        enabled: bool,
        ram_factor: float,
        avail_ram_fn: Callable[[], float | None],
        log_prefix: str,
        warmup_wait_s: float = 60.0,
        min_free_headroom_gb: float = 12.0,
    ) -> None:
        self._loader = loader
        self._enabled = bool(enabled) and (loader is not None)
        self._ram_factor = max(0.5, float(ram_factor))
        self._avail_ram_fn = avail_ram_fn
        self._log_prefix = log_prefix
        self._warmup_wait_s = max(0.0, float(warmup_wait_s))
        self._min_free_headroom_gb = max(0.0, float(min_free_headroom_gb))
        self._lock = threading.Lock()
        self._generation: int = 0
        self._target_model_id: str | None = None
        self._started: bool = False
        self._thread: threading.Thread | None = None
        self._result: Any = None
        self._error: str | None = None
        self._load_s: float = 0.0
        self._cancelled = threading.Event()
        self._warmup_gate: threading.Event | None = None
        self._skipped_models: set[str] = set()

    def _resolve_ready_disk_path(self, model_id: str, prefetcher: AsyncStagePrefetcher) -> str | None:
        p = prefetcher.peek_model_path(model_id)
        if p:
            return p
        if model_id and os.path.isdir(model_id):
            return model_id
        if model_id and "/" in model_id:
            try:
                from velarun.models.download import cached_snapshot

                snap = cached_snapshot(model_id)
                if snap:
                    return snap
            except Exception:
                pass
        return None

    def schedule(
        self,
        next_model_id: str,
        prefetcher: AsyncStagePrefetcher,
        *,
        warmup_gate: threading.Event | None = None,
    ) -> bool:
        if not self._enabled or not next_model_id:
            return False
        with self._lock:
            if self._target_model_id == next_model_id or next_model_id in self._skipped_models:
                return False
            self._generation += 1
            gen = self._generation
            self._cancelled.clear()
            self._warmup_gate = warmup_gate
        ready_path = self._resolve_ready_disk_path(next_model_id, prefetcher)
        if ready_path is not None:
            return self._try_launch(next_model_id, ready_path, expected_gen=gen)
        mkey = f"model:{next_model_id}"
        if prefetcher.pool.enabled and prefetcher.pool.has_key(mkey):
            with self._lock:
                if self._generation != gen or self._started or self._target_model_id == next_model_id:
                    return False
                self._target_model_id = next_model_id
            prefetcher.pool.on_asset_ready(
                mkey,
                lambda _k, val, mid=next_model_id, g=gen: self._on_disk_ready(mid, str(val), g),
            )
            return True
        return False

    def _on_disk_ready(self, model_id: str, local_path: str, expected_gen: int) -> None:
        with self._lock:
            if (
                self._cancelled.is_set()
                or self._generation != expected_gen
                or self._target_model_id != model_id
                or self._started
            ):
                return
        self._try_launch(model_id, local_path, expected_gen=expected_gen)

    def _try_launch(self, model_id: str, local_path: str, *, expected_gen: int) -> bool:
        if self._loader is None:
            return False
        est_gb = estimate_model_size_gb(model_id, local_path=local_path)
        disk_gb = float(est_gb) if est_gb is not None else 0.0
        # Require generous free RAM headroom above model load footprint so task-level CPU caches
        # never collide with a 14-18 GiB background CPU model load on <=64 GiB VMs.
        need_gb = max(8.0, disk_gb * self._ram_factor + max(4.0, self._min_free_headroom_gb))
        try:
            avail_gb = self._avail_ram_fn()
        except Exception:
            avail_gb = None
        if avail_gb is None or float(avail_gb) < need_gb:
            with self._lock:
                self._skipped_models.add(model_id)
                if self._generation == expected_gen and self._target_model_id == model_id:
                    self._target_model_id = None
            avail_s = f"{float(avail_gb):.1f}G" if avail_gb is not None else "unknown"
            _atomic_print(
                f"{self._log_prefix} Skip host-RAM double-buffer for {model_id} "
                f"(avail_ram={avail_s} < need={need_gb:.1f}G)"
            )
            return False

        with self._lock:
            if self._cancelled.is_set() or self._generation != expected_gen or self._started:
                return False
            self._target_model_id = model_id
            self._started = True
            self._result = None
            self._error = None
            self._load_s = 0.0
            gate = self._warmup_gate
            thr = threading.Thread(
                target=self._worker,
                args=(model_id, local_path, expected_gen, gate, float(avail_gb), float(need_gb)),
                name=f"vr-cpu-dblbuf-{model_id.split('/')[-1][:20]}",
                daemon=True,
            )
            self._thread = thr
            thr.start()
        return True

    def _worker(
        self,
        model_id: str,
        local_path: str,
        expected_gen: int,
        warmup_gate: threading.Event | None,
        avail_gb: float,
        need_gb: float,
    ) -> None:
        assert self._loader is not None
        # Hold background Host-RAM load until current GPU model finishes Triton JIT / first-step warmup
        # (prevents 18 GB safetensors CPU reads from contending on CPU cores & GIL during cold compile!).
        if warmup_gate is not None and self._warmup_wait_s > 0.0 and not warmup_gate.is_set():
            deadline = time.monotonic() + self._warmup_wait_s
            while not warmup_gate.is_set():
                if self._cancelled.is_set() or self._generation != expected_gen:
                    return
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                warmup_gate.wait(timeout=min(0.25, rem))
        if self._cancelled.is_set() or self._generation != expected_gen:
            return
        # Re-check live Host RAM AFTER warmup wait: if the active GPU task already allocated
        # large CPU caches during warmup, skip double-buffering instead of tipping the VM into OOM!
        try:
            live_avail = self._avail_ram_fn()
        except Exception:
            live_avail = avail_gb
        if live_avail is not None and float(live_avail) < float(need_gb):
            with self._lock:
                self._skipped_models.add(model_id)
                if self._generation == expected_gen and self._target_model_id == model_id:
                    self._target_model_id = None
                    self._started = False
            _atomic_print(
                f"{self._log_prefix} Skip host-RAM double-buffer for {model_id} after warmup "
                f"(live avail_ram={float(live_avail):.1f}G < need={need_gb:.1f}G)"
            )
            return
        eff_avail = float(live_avail) if live_avail is not None else float(avail_gb)
        _atomic_print(
            f"{self._log_prefix} Host-RAM double-buffering next model={model_id} in background "
            f"(avail_ram={eff_avail:.1f}G >= need={need_gb:.1f}G)"
        )
        t0 = time.perf_counter()
        try:
            obj = self._loader(model_id, local_path)
            dt = time.perf_counter() - t0
            with self._lock:
                if self._cancelled.is_set() or self._generation != expected_gen or self._target_model_id != model_id:
                    del obj
                    gc.collect()
                    return
                self._result = obj
                self._load_s = dt
                self._error = None
        except Exception as exc:
            with self._lock:
                if self._generation == expected_gen and self._target_model_id == model_id:
                    self._error = f"{type(exc).__name__}: {exc}"
                    self._result = None

    def release_warmup_gate(self) -> None:
        with self._lock:
            g = self._warmup_gate
        if g is not None:
            g.set()

    def take(self, model_id: str) -> tuple[Any | None, float]:
        thr: threading.Thread | None = None
        matched = False
        gate_to_wake: threading.Event | None = None
        with self._lock:
            gate_to_wake = self._warmup_gate
            if self._target_model_id == model_id and self._started:
                thr = self._thread
                matched = True
            elif self._started and self._thread is not None:
                # Target did not match — cancel & join active preloader thread cleanly before freeing
                # so Host RAM never double-occupies across the discarded and incoming model.
                self._generation += 1
                self._cancelled.set()
                thr = self._thread
        if gate_to_wake is not None:
            gate_to_wake.set()
        if thr is not None and thr.is_alive():
            thr.join()
        with self._lock:
            if matched and self._target_model_id == model_id and self._started:
                res = self._result
                err = self._error
                dt = self._load_s
                self._generation += 1
                self._result = None
                self._error = None
                self._load_s = 0.0
                self._target_model_id = None
                self._started = False
                self._thread = None
                if err is not None:
                    _atomic_print(
                        f"{self._log_prefix}[WARN] Host-RAM double-buffer failed for {model_id}: {err} "
                        "(falling back to direct load)"
                    )
                    return None, 0.0
                return res, dt
            # Target did not match or never started — invalidate pending callbacks and release stale slot
            self._generation += 1
            self._result = None
            self._error = None
            self._load_s = 0.0
            self._target_model_id = None
            self._started = False
            self._thread = None
        gc.collect()
        return None, 0.0

    def cancel_and_clear(self) -> None:
        with self._lock:
            self._generation += 1
            self._cancelled.set()
            g = self._warmup_gate
            self._warmup_gate = None
            self._result = None
            self._error = None
            self._target_model_id = None
            self._started = False
            self._thread = None
        if g is not None:
            g.set()
        gc.collect()


@dataclass
class ResidentModelContext:
    """Live per-model state held resident in GPU memory across consecutive same-model tasks.

    Zero-Trust capability boundaries:
      - `engine`: canonical managed inference engine slot (e.g. `celeris.Celeris`), owned and
        cleaned up deterministically by `ResidentChainRunner` across hot-switches and unloads.
      - `task_scratch`: per-task ephemeral dict wiped unconditionally after every task exits.
      - `extras`: legacy per-model shared cache (kept synced with `engine` via `"celeris_engine"`).
    """

    model_id: str
    model: Any
    tokenizer: Any
    meta: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
    local_model_path: str | None = None
    load_s: float = 0.0
    current_assets: dict[str, Any] = field(default_factory=dict)
    engine: Any = None
    task_scratch: dict[str, Any] = field(default_factory=dict)

    def get_or_create_engine(self, factory: Callable[[], Any]) -> Any:
        """Return the managed resident engine (creating it once via `factory` if absent)."""
        if self.engine is None and isinstance(self.extras, dict):
            legacy = self.extras.get("celeris_engine")
            if legacy is not None:
                self.engine = legacy
        if self.engine is None:
            self.engine = factory()
            if isinstance(self.extras, dict):
                self.extras["celeris_engine"] = self.engine
        return self.engine

    def set_engine(self, engine: Any) -> Any:
        """Bind a managed engine to this model context (closing any superseded engine cleanly)."""
        if self.engine is not None and self.engine is not engine:
            self.close_engine()
        self.engine = engine
        if isinstance(self.extras, dict):
            if engine is None:
                self.extras.pop("celeris_engine", None)
            else:
                self.extras["celeris_engine"] = engine
        return engine

    def close_engine(self) -> None:
        """Deterministically close the managed engine (and clear legacy `"celeris_engine"` alias)."""
        eng = self.engine
        self.engine = None
        if isinstance(self.extras, dict):
            legacy = self.extras.pop("celeris_engine", None)
            if eng is None:
                eng = legacy
        if eng is not None:
            close_fn = getattr(eng, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


@dataclass
class ResidentTaskSpec:
    """Declarative specification for one task executed inside `ResidentChainRunner`."""

    name: str
    model_id: str
    run_fn: Callable[[ResidentModelContext, Any], Any]
    done_file: str | Path | None = None
    is_done_fn: Callable[[], bool] | None = None
    dataset_fn: Callable[[], Any] | None = None
    dataset_key: str | None = None
    assets: dict[str, Callable[[], Any]] = field(default_factory=dict)
    min_free_disk_gb: float = 6.0
    disk_probe_dir: str | None = None
    model_download_kwargs: dict[str, Any] = field(default_factory=dict)
    payload: Any = None

    def is_done(self) -> bool:
        if self.is_done_fn is not None and bool(self.is_done_fn()):
            return True
        if self.done_file:
            p = Path(str(self.done_file))
            return p.is_file() and p.stat().st_size > 0
        return False


@dataclass
class ResidentChainSummary:
    """Structured execution report returned by `ResidentChainRunner.run`."""

    completed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    hot_switches: int = 0
    model_loads: int = 0
    elapsed_s: float = 0.0
    prefetch_stats: dict[str, Any] = field(default_factory=dict)
    audit_reports: list[dict[str, Any]] = field(default_factory=list)
    taint_recycles: int = 0

    @property
    def ok(self) -> bool:
        return not self.failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "completed": list(self.completed),
            "skipped": list(self.skipped),
            "failed": dict(self.failed),
            "hot_switches": int(self.hot_switches),
            "model_loads": int(self.model_loads),
            "elapsed_s": float(self.elapsed_s),
            "prefetch_stats": dict(self.prefetch_stats),
            "audit_reports": list(self.audit_reports),
            "taint_recycles": int(self.taint_recycles),
        }


def _coerce_model_context(
    raw: Any,
    *,
    model_id: str,
    local_model_path: str | None,
    load_s: float,
) -> ResidentModelContext:
    if isinstance(raw, ResidentModelContext):
        if not raw.model_id:
            raw.model_id = model_id
        if raw.local_model_path is None:
            raw.local_model_path = local_model_path
        if raw.load_s <= 0.0:
            raw.load_s = load_s
        return raw
    if isinstance(raw, tuple) and len(raw) >= 2:
        model = raw[0]
        tokenizer = raw[1]
        meta = dict(raw[2]) if len(raw) >= 3 and isinstance(raw[2], dict) else {}
        return ResidentModelContext(
            model_id=model_id,
            model=model,
            tokenizer=tokenizer,
            meta=meta,
            local_model_path=local_model_path,
            load_s=load_s,
        )
    raise TypeError(
        "model_loader must return a ResidentModelContext or a (model, tokenizer[, meta]) tuple; "
        f"got {type(raw).__name__}"
    )


class ResidentChainRunner:
    """Single-process persistent GPU runner with hot-switching and RAII async prefetch."""

    def __init__(
        self,
        *,
        model_loader: Callable[..., ResidentModelContext | tuple[Any, ...]],
        model_unloader: Callable[[ResidentModelContext], None] | None = None,
        prefetch_enabled: bool = True,
        prefetch_workers: int = 2,
        max_concurrent_models: int = 1,
        prewarm_pagecache: bool = False,
        prune_completed_models: bool = False,
        model_resolver: Callable[..., str] | None = None,
        can_prefetch_model_fn: Callable[..., tuple[bool, str, dict[str, Any] | None]] | None = None,
        isolate_errors: bool = True,
        clear_cuda_between_tasks: bool = True,
        record_autoprof: bool = True,
        detach_model_storage_on_unload: bool = True,
        order_policy: Literal["keep", "smallest_first"] = "keep",
        defer_next_model_until_loaded: bool = True,
        cpu_model_loader: Callable[[str, str | None], Any] | None = None,
        host_ram_double_buffer: bool = True,
        double_buffer_ram_factor: float = 2.5,
        double_buffer_warmup_wait_s: float = 60.0,
        double_buffer_min_free_gb: float = 12.0,
        isolation_policy: TaskIsolationPolicy | None = None,
        on_task_start: Callable[[ResidentTaskSpec, int, int], None] | None = None,
        on_task_complete: Callable[[ResidentTaskSpec, float], None] | None = None,
        on_task_error: Callable[[ResidentTaskSpec, BaseException, str], None] | None = None,
        batch_ctl: Any | None = None,
        log_prefix: str = "[ResidentChain]",
    ) -> None:
        self.model_loader = model_loader
        self.model_unloader = model_unloader
        self.prefetch_enabled = bool(prefetch_enabled)
        self.prefetch_workers = max(1, int(prefetch_workers))
        self.max_concurrent_models = max(1, int(max_concurrent_models))
        self.prewarm_pagecache = bool(prewarm_pagecache)
        self.prune_completed_models = bool(prune_completed_models)
        self.model_resolver = model_resolver
        self.can_prefetch_model_fn = can_prefetch_model_fn
        self.isolate_errors = bool(isolate_errors)
        self.clear_cuda_between_tasks = bool(clear_cuda_between_tasks)
        self.record_autoprof = bool(record_autoprof)
        self.detach_model_storage_on_unload = bool(detach_model_storage_on_unload)
        self.order_policy: Literal["keep", "smallest_first"] = (
            "smallest_first" if str(order_policy).strip().lower() == "smallest_first" else "keep"
        )
        self.defer_next_model_until_loaded = bool(defer_next_model_until_loaded)
        self.cpu_model_loader = cpu_model_loader
        self.host_ram_double_buffer = bool(host_ram_double_buffer)
        self.double_buffer_ram_factor = float(double_buffer_ram_factor)
        self.double_buffer_warmup_wait_s = max(0.0, float(double_buffer_warmup_wait_s))
        self.double_buffer_min_free_gb = max(0.0, float(double_buffer_min_free_gb))
        self.isolation_policy: TaskIsolationPolicy = (
            isolation_policy if isolation_policy is not None else TaskIsolationPolicy()
        )
        self.on_task_start = on_task_start
        self.on_task_complete = on_task_complete
        self.on_task_error = on_task_error
        self.batch_ctl = batch_ctl
        self.log_prefix = str(log_prefix)

    def _unload_context(self, ctx: ResidentModelContext | None, *, batch_ctl: Any | None = None) -> None:
        if ctx is None:
            return
        model_id = str(ctx.model_id or "")
        seen_ctls: set[int] = set()
        try:
            ctx.current_assets.clear()
            ctx.task_scratch.clear()
            if self.model_unloader is not None:
                self.model_unloader(ctx)
        finally:
            ctx.close_engine()
            # Defensively close/release any engine-like objects & reset any EvalBatchClient in ctx.extras/meta
            for container in (ctx.extras, ctx.meta):
                if not isinstance(container, dict):
                    continue
                for val in list(container.values()):
                    if val is None or val is ctx.model or val is ctx.tokenizer:
                        continue
                    reset_fn = getattr(val, "reset_for_model_switch", None)
                    if callable(reset_fn):
                        if id(val) not in seen_ctls:
                            seen_ctls.add(id(val))
                            try:
                                reset_fn()
                            except Exception:
                                pass
                        continue
                    rel_fn = getattr(val, "release_all", None)
                    if callable(rel_fn):
                        try:
                            rel_fn()
                        except Exception:
                            pass
                    close_fn = getattr(val, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
            for ctl_cand in (batch_ctl, self.batch_ctl):
                if ctl_cand is not None and id(ctl_cand) not in seen_ctls:
                    reset_fn = getattr(ctl_cand, "reset_for_model_switch", None)
                    if callable(reset_fn):
                        seen_ctls.add(id(ctl_cand))
                        try:
                            reset_fn()
                        except Exception:
                            pass
            reset_sdpa_guard_state()
            model_obj = ctx.model
            if model_obj is not None:
                is_module_like = callable(getattr(model_obj, "parameters", None)) or callable(
                    getattr(model_obj, "modules", None)
                )
                if is_module_like:
                    try:
                        from celeris import release_model_caches  # type: ignore[import-not-found]

                        release_model_caches(model_obj, clear_cublas=False)
                    except Exception:
                        pass
                    if hasattr(model_obj, "_hf_hook") or any(
                        hasattr(m, "_hf_hook") for m in (model_obj.modules() if callable(getattr(model_obj, "modules", None)) else ())
                    ):
                        try:
                            from accelerate.hooks import remove_hook_from_submodules  # type: ignore[import-not-found]

                            remove_hook_from_submodules(model_obj)
                        except Exception:
                            pass
                if self.detach_model_storage_on_unload and is_module_like:
                    try:
                        import torch as _torch_detach  # type: ignore[import-not-found]
                    except ImportError:
                        _torch_detach = None  # type: ignore[assignment]
                    if _torch_detach is not None:
                        empty_cpu = _torch_detach.empty(0)
                        try:
                            with _torch_detach.no_grad():
                                params_fn = getattr(model_obj, "parameters", None)
                                if callable(params_fn):
                                    for p in params_fn():
                                        if getattr(p, "is_cuda", False):
                                            try:
                                                p.data = empty_cpu
                                                if getattr(p, "grad", None) is not None:
                                                    p.grad = None
                                            except Exception:
                                                pass
                                bufs_fn = getattr(model_obj, "buffers", None)
                                if callable(bufs_fn):
                                    for b in bufs_fn():
                                        if getattr(b, "is_cuda", False):
                                            try:
                                                b.data = empty_cpu
                                            except Exception:
                                                pass
                        except Exception:
                            pass
            ctx.extras.clear()
            ctx.model = None
            ctx.tokenizer = None
            model_obj = None
        clear_cuda(release_workspaces=True)
        try:
            import torch as _torch_diag  # type: ignore[import-not-found]
        except ImportError:
            _torch_diag = None  # type: ignore[assignment]
        if (
            _torch_diag is not None
            and _torch_diag.cuda.is_available()
            and (not hasattr(_torch_diag.cuda, "is_initialized") or _torch_diag.cuda.is_initialized())
        ):
            try:
                alloc_gb = float(_torch_diag.cuda.memory_allocated()) / float(1024**3)
                res_gb = float(_torch_diag.cuda.memory_reserved()) / float(1024**3)
                free_b, tot_b = _torch_diag.cuda.mem_get_info()
                free_gb = float(free_b) / float(1024**3)
                tot_gb = float(tot_b) / float(1024**3)
                _atomic_print(
                    f"{self.log_prefix} Unloaded {model_id} -> "
                    f"VRAM alloc={alloc_gb:.2f}G res={res_gb:.2f}G free={free_gb:.2f}/{tot_gb:.2f}G"
                )
                if alloc_gb > 0.25:
                    top_leaks = _diagnose_cuda_leaks(_torch_diag, top_k=3)
                    _atomic_print(
                        f"{self.log_prefix}[WARN] Residual CUDA VRAM after unload of {model_id} "
                        f"(alloc={alloc_gb:.2f}G > 0.25G)! Top remaining tensors: {top_leaks}"
                    )
            except Exception:
                pass

    def run(self, tasks: Sequence[ResidentTaskSpec]) -> ResidentChainSummary:
        """Execute all pending tasks in order, hot-switching same-model tasks with zero reload."""
        tasks_all = list(tasks)
        pending: list[ResidentTaskSpec] = []
        skipped: list[str] = []
        for t in tasks_all:
            if t.is_done():
                skipped.append(t.name)
            else:
                pending.append(t)

        if skipped:
            _atomic_print(
                f"{self.log_prefix} Skipping {len(skipped)} already-completed task(s): {skipped}"
            )
        if not pending:
            _atomic_print(f"{self.log_prefix} All planned tasks already complete — exiting cleanly.")
            return ResidentChainSummary(skipped=skipped)

        if self.order_policy == "smallest_first" and len(pending) > 1:
            orig_names = [t.name for t in pending]
            pending = _reorder_tasks_smallest_first(pending)
            new_names = [t.name for t in pending]
            if new_names != orig_names:
                _atomic_print(
                    f"{self.log_prefix} order_policy=smallest_first reordered tasks -> {new_names}"
                )

        prefetcher = AsyncStagePrefetcher(
            max_workers=self.prefetch_workers,
            max_concurrent_models=self.max_concurrent_models,
            model_resolver=self.model_resolver,
            can_prefetch_model_fn=self.can_prefetch_model_fn,
            enabled=self.prefetch_enabled,
        )
        last_idx_by_model: dict[str, int] = {}
        for pos, t in enumerate(pending):
            last_idx_by_model[t.model_id] = pos
        failed_models: set[str] = set()

        def _make_model_pruner(done_model_id: str, last_pos: int) -> Callable[[Any], None]:
            future_models = sorted({pending[j].model_id for j in range(last_pos + 1, len(pending))})

            def _prune(_val: Any) -> None:
                if done_model_id in failed_models:
                    _atomic_print(
                        f"{self.log_prefix}[prune:{done_model_id}] Skipped disk prune because a task using this model failed"
                    )
                    return
                try:
                    from velarun.models.download import prune_unused_hf_models

                    keep_models = sorted(set(future_models) | set(failed_models))
                    prune_unused_hf_models(
                        keep_models=keep_models,
                        current_model="",
                        min_free_gb=0.0,
                        tag=f"{self.log_prefix}[prune:{done_model_id}]",
                    )
                except Exception:
                    pass

            return _prune

        stage_specs = []
        for t in pending:
            evict_fns: dict[str, Callable[[Any], None]] = {}
            if self.prune_completed_models and self.prefetch_enabled and t.model_id:
                evict_fns["model"] = _make_model_pruner(t.model_id, last_idx_by_model[t.model_id])
            stage_specs.append(
                StagePrefetchSpec(
                    stage_id=t.name,
                    model_id=t.model_id if self.prefetch_enabled else None,
                    dataset_fn=t.dataset_fn,
                    dataset_key=t.dataset_key,
                    assets=dict(t.assets),
                    evict_fns=evict_fns,
                    min_free_disk_gb=t.min_free_disk_gb,
                    disk_probe_dir=t.disk_probe_dir,
                    prewarm_pagecache=self.prewarm_pagecache,
                    model_download_kwargs=dict(t.model_download_kwargs),
                )
            )

        distinct_models = {t.model_id for t in pending if t.model_id}
        use_defer_gate = self.defer_next_model_until_loaded and self.prefetch_enabled and len(distinct_models) > 1
        if use_defer_gate:
            prefetcher.pause_model_prefetch(allow_keys={f"model:{pending[0].model_id}"})
        prefetcher.plan_stages(stage_specs)

        dbl_buf = _CpuDoubleBuffer(
            loader=self.cpu_model_loader,
            enabled=self.host_ram_double_buffer,
            ram_factor=self.double_buffer_ram_factor,
            avail_ram_fn=_host_avail_ram_gb,
            log_prefix=self.log_prefix,
            warmup_wait_s=self.double_buffer_warmup_wait_s,
            min_free_headroom_gb=self.double_buffer_min_free_gb,
        )
        sandbox = TaskSandbox(self.isolation_policy)

        cur_ctx: ResidentModelContext | None = None
        steady_vram_gb: float | None = None
        steady_rss_gb: float | None = None
        completed: list[str] = []
        failed: dict[str, str] = {}
        task_telemetry: list[dict[str, Any]] = []
        audit_reports: list[dict[str, Any]] = []
        hot_switches = 0
        model_loads = 0
        taint_recycles = 0
        pf_stats: dict[str, Any] = {}
        t_all0 = time.perf_counter()
        loader_accepts_cpu = _accepts_kwarg(self.model_loader, "cpu_preloaded")
        tainted_exit_exc: TaintedWorkerExit | None = None

        try:
            for idx, task in enumerate(pending, start=1):
                if task.is_done():
                    skipped.append(task.name)
                    continue

                _atomic_print(
                    f"\n{self.log_prefix} ({idx}/{len(pending)}) Task={task.name} | model={task.model_id}"
                )
                if self.on_task_start is not None:
                    self.on_task_start(task, idx, len(pending))

                pf_res = None
                did_hot_switch = False
                task_failed = False
                next_task = pending[idx] if idx < len(pending) else None
                next_same_model = next_task is not None and next_task.model_id == task.model_id
                next_diff_model = next(
                    (pending[j].model_id for j in range(idx, len(pending)) if pending[j].model_id != task.model_id),
                    None,
                )
                sb_snap = None
                try:
                    pf_res = prefetcher.get(task.name, raise_on_error=False)
                    if pf_res is not None and pf_res.error:
                        _atomic_print(
                            f"{self.log_prefix}[WARN] Prefetch note for {task.name}: {pf_res.error} "
                            "(falling back to direct load)"
                        )

                    if cur_ctx is None or cur_ctx.model_id != task.model_id:
                        if cur_ctx is not None:
                            _atomic_print(
                                f"{self.log_prefix} Unloading resident model={cur_ctx.model_id} -> switching to {task.model_id}"
                            )
                            old_ctx = cur_ctx
                            cur_ctx = None
                            steady_vram_gb = None
                            steady_rss_gb = None
                            self._unload_context(old_ctx)
                            del old_ctx

                        t_ld0 = time.perf_counter()
                        local_path = (
                            pf_res.model_path if (pf_res is not None and pf_res.model_path) else None
                        )
                        if use_defer_gate:
                            prefetcher.pause_model_prefetch(allow_keys={f"model:{task.model_id}"})
                        cpu_obj, cpu_preload_s = dbl_buf.take(task.model_id)
                        used_cpu_preload = False
                        try:
                            if cpu_obj is not None:
                                if loader_accepts_cpu:
                                    raw_loaded = self.model_loader(
                                        task.model_id, local_path, cpu_preloaded=cpu_obj
                                    )
                                    used_cpu_preload = True
                                elif isinstance(cpu_obj, ResidentModelContext) or (
                                    isinstance(cpu_obj, tuple) and len(cpu_obj) >= 2
                                ):
                                    raw_loaded = _move_obj_to_cuda(cpu_obj)
                                    used_cpu_preload = True
                                else:
                                    cpu_obj = None
                                    raw_loaded = self.model_loader(task.model_id, local_path)
                            else:
                                raw_loaded = self.model_loader(task.model_id, local_path)
                        finally:
                            cpu_obj = None
                            if use_defer_gate:
                                prefetcher.resume_model_prefetch()
                        ld_dt = time.perf_counter() - t_ld0
                        cur_ctx = _coerce_model_context(
                            raw_loaded,
                            model_id=task.model_id,
                            local_model_path=local_path,
                            load_s=ld_dt,
                        )
                        raw_loaded = None
                        steady_vram_gb = None
                        steady_rss_gb = None
                        model_loads += 1
                        fold_s = float(pf_res.folded_s) if pf_res is not None else 0.0
                        src_tag = (
                            f"cpu_double_buffer({cpu_preload_s:.1f}s)"
                            if used_cpu_preload
                            else ("local_prefetch" if local_path else "direct")
                        )
                        _atomic_print(
                            f"{self.log_prefix} Loaded resident model={task.model_id} in {ld_dt:.1f}s "
                            f"(src={src_tag}, folded_prefetch={fold_s:.1f}s)"
                        )
                    else:
                        did_hot_switch = True
                        hot_switches += 1
                        _atomic_print(
                            f"{self.log_prefix} HOT-SWITCH -> {task.name} on resident model={cur_ctx.model_id} "
                            "(0.0s model reload, live engine caches preserved)"
                        )

                    global _ACTIVE_DBLBUF_GATE
                    task_warmup_gate: threading.Event | None = None
                    if next_diff_model is not None:
                        if (not did_hot_switch) and self.double_buffer_warmup_wait_s > 0.0 and _is_cuda_model(cur_ctx.model):
                            task_warmup_gate = threading.Event()
                            with _DBLBUF_WARMUP_LOCK:
                                _ACTIVE_DBLBUF_GATE = task_warmup_gate
                        dbl_buf.schedule(next_diff_model, prefetcher, warmup_gate=task_warmup_gate)

                    cur_ctx.current_assets = dict(pf_res.assets) if (pf_res is not None and pf_res.assets) else {}
                    cur_ctx.task_scratch.clear()
                    # Sync legacy `extras["celeris_engine"]` into managed `ctx.engine` before snapshot
                    if cur_ctx.engine is None and isinstance(cur_ctx.extras, dict) and cur_ctx.extras.get("celeris_engine") is not None:
                        cur_ctx.engine = cur_ctx.extras["celeris_engine"]
                    if self.isolation_policy.enabled:
                        sb_snap = sandbox.snapshot(cur_ctx.model, had_engine=(cur_ctx.engine is not None))
                    if self.record_autoprof:
                        try:
                            from velarun.profiler import autoprof as _vr_prof  # type: ignore[import-not-found]

                            _vr_prof.begin_segment(task.name)
                        except Exception:
                            pass
                    t_task0 = time.perf_counter()
                    task.run_fn(cur_ctx, pf_res.dataset if pf_res is not None else None)
                    task_dt = time.perf_counter() - t_task0
                    completed.append(task.name)
                    task_telemetry.append({
                        "task": task.name,
                        "model_id": task.model_id,
                        "status": "ok",
                        "elapsed_s": round(task_dt, 2),
                        "hot_switched": bool(did_hot_switch),
                    })
                    if self.on_task_complete is not None:
                        self.on_task_complete(task, task_dt)
                    _atomic_print(f"{self.log_prefix} Completed {task.name} in {task_dt:.1f}s")
                except (KeyboardInterrupt, SystemExit):
                    if task.model_id:
                        failed_models.add(task.model_id)
                    raise
                except BaseException as exc:
                    task_failed = True
                    if task.model_id:
                        failed_models.add(task.model_id)
                    tb_str = traceback.format_exc()
                    err_str = f"{type(exc).__name__}: {exc}"
                    err_repr = repr(exc)
                    failed[task.name] = err_str
                    task_telemetry.append({
                        "task": task.name,
                        "model_id": task.model_id,
                        "status": "failed",
                        "error": err_str,
                    })
                    if not self.isolate_errors:
                        if self.on_task_error is not None:
                            self.on_task_error(task, exc, tb_str)
                        raise
                    _clear_exception_frames(exc)
                    if self.on_task_error is not None:
                        self.on_task_error(task, exc, tb_str)
                    del exc
                    _atomic_print(
                        f"{self.log_prefix}[ERROR] Isolated failure in task={task.name}: {err_repr} "
                        f"— continuing remaining tasks!\n{tb_str}"
                    )
                finally:
                    with _DBLBUF_WARMUP_LOCK:
                        if _ACTIVE_DBLBUF_GATE is not None:
                            _ACTIVE_DBLBUF_GATE.set()
                            _ACTIVE_DBLBUF_GATE = None
                    dbl_buf.release_warmup_gate()
                    if cur_ctx is not None:
                        cur_ctx.current_assets.clear()
                        cur_ctx.task_scratch.clear()
                        if cur_ctx.engine is None and isinstance(cur_ctx.extras, dict) and cur_ctx.extras.get("celeris_engine") is not None:
                            cur_ctx.engine = cur_ctx.extras["celeris_engine"]
                    if pf_res is not None:
                        pf_res.release()
                        pf_res = None

                    # Zero-Trust post-task audit, mechanical hook/patch restoration, heap trim & Taint-Recycle
                    audit_rep: TaskAuditReport | None = None
                    if self.isolation_policy.enabled and cur_ctx is not None and sb_snap is not None:
                        audit_rep = sandbox.audit_and_cleanup(
                            sb_snap,
                            cur_ctx.model,
                            task_name=task.name,
                            engine=cur_ctx.engine,
                            task_failed=task_failed,
                            next_same_model=next_same_model,
                            steady_vram_gb=steady_vram_gb,
                            steady_rss_gb=steady_rss_gb,
                        )
                        audit_reports.append(audit_rep.to_dict())
                        if not audit_rep.clean:
                            notes = []
                            if audit_rep.stripped_hooks:
                                notes.append(f"stripped_hooks={audit_rep.stripped_hooks}")
                            if audit_rep.restored_forward_patches:
                                notes.append(f"restored_fwd={audit_rep.restored_forward_patches}")
                            if audit_rep.restored_module_patches:
                                notes.append(f"restored_mod={audit_rep.restored_module_patches}")
                            if audit_rep.restored_globals:
                                notes.append(f"restored_globals={audit_rep.restored_globals}")
                            if audit_rep.taint_reasons:
                                notes.append(f"taint={audit_rep.taint_reasons}")
                            sev = "[ALERT][STATE_CONTAMINATION]" if audit_rep.tainted else "[WARN][ZERO_TRUST_CLEANUP]"
                            _atomic_print(
                                f"{self.log_prefix} {sev} task={task.name} ({', '.join(notes)}) "
                                f"audit={audit_rep.audit_ms:.1f}ms"
                            )
                        # Latch steady-state baseline after first clean task establishes resident engine
                        if not audit_rep.tainted and not task_failed and steady_vram_gb is None:
                            steady_vram_gb = _cuda_allocated_gb()
                            steady_rss_gb = process_rss_gb()

                    # Avoid empty_cache() allocator teardown on healthy same-model hot-switches!
                    switching_model = next_task is None or next_task.model_id != task.model_id
                    if self.clear_cuda_between_tasks and (task_failed or switching_model):
                        clear_cuda(release_workspaces=bool(task_failed))
                    elif task_failed:
                        gc.collect()
                        trim_host_heap()

                    # Taint-Recycle quarantine: NEVER carry a tainted worker state into the next task!
                    has_more_tasks = any((not pending[j].is_done()) for j in range(idx, len(pending)))
                    if audit_rep is not None and audit_rep.tainted and has_more_tasks:
                        want_proc_exit = bool(
                            self.isolation_policy.exit_on_taint
                            or os.environ.get("VR_ZERO_TRUST_TAINT_EXIT", "0").strip() == "1"
                        )
                        taint_recycles += 1
                        if want_proc_exit:
                            _atomic_print(
                                f"{self.log_prefix} [ALERT][TAINT_RECYCLE] task={task.name} tainted worker "
                                f"({audit_rep.taint_reasons}) -> exiting with rc={TaintedWorkerExit(audit_rep).code} "
                                "for clean OS process respawn!"
                            )
                            tainted_exit_exc = TaintedWorkerExit(audit_rep)
                        elif self.isolation_policy.taint_recycle_in_process_reload and cur_ctx is not None:
                            _atomic_print(
                                f"{self.log_prefix} [WARN][TAINT_RECYCLE] task={task.name} tainted resident state "
                                f"({audit_rep.taint_reasons}) -> forcing clean model reload before next task!"
                            )
                            old_t = cur_ctx
                            cur_ctx = None
                            steady_vram_gb = None
                            steady_rss_gb = None
                            self._unload_context(old_t)
                            del old_t

                if tainted_exit_exc is not None:
                    raise tainted_exit_exc
        finally:
            with _DBLBUF_WARMUP_LOCK:
                if _ACTIVE_DBLBUF_GATE is not None:
                    _ACTIVE_DBLBUF_GATE.set()
                    _ACTIVE_DBLBUF_GATE = None
            if use_defer_gate:
                prefetcher.resume_model_prefetch()
            dbl_buf.cancel_and_clear()
            pf_stats = prefetcher.stats()
            if self.record_autoprof:
                try:
                    from velarun.profiler import autoprof as _vr_prof  # type: ignore[import-not-found]

                    _vr_prof.record_metric("prefetch", pf_stats)
                    _vr_prof.record_metric(
                        "resident_tasks",
                        {
                            "completed": len(completed),
                            "skipped": len(skipped),
                            "failed": len(failed),
                            "model_loads": int(model_loads),
                            "hot_switches": int(hot_switches),
                            "taint_recycles": int(taint_recycles),
                            "tasks": task_telemetry,
                            "audits": audit_reports,
                        },
                    )
                except Exception:
                    pass
            old_ctx = cur_ctx
            cur_ctx = None
            self._unload_context(old_ctx)
            del old_ctx
            prefetcher.close()

        tot_s = time.perf_counter() - t_all0
        _atomic_print(
            f"\n{self.log_prefix} CHAIN DONE in {tot_s:.1f}s | completed={len(completed)} "
            f"| skipped={len(skipped)} | failed={len(failed)} "
            f"| model_loads={model_loads} | hot_switches={hot_switches}"
            + (f" | taint_recycles={taint_recycles}" if taint_recycles else "")
        )
        return ResidentChainSummary(
            completed=completed,
            skipped=skipped,
            failed=failed,
            hot_switches=hot_switches,
            model_loads=model_loads,
            elapsed_s=tot_s,
            prefetch_stats=pf_stats,
            audit_reports=audit_reports,
            taint_recycles=taint_recycles,
        )
