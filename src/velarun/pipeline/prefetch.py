"""Fine-grained RAII asynchronous asset pool folding model & dataset prep with instant last-use eviction.

Replaces coarse stage-only prefetching with compiler-style liveness analysis + RAII smart handles:
  - Every individual resource (model weights, benchmark dataset, extracted archive, prompt cache)
    is registered as an independent `AssetSpec` with a `loader` and optional `evict_fn`.
  - `AsyncAssetPool.plan(tasks)` computes exact `remaining_uses[key]` across all upcoming tasks
    and immediately overlaps background prefetching of upcoming models & datasets with active GPU work.
  - Consumers acquire resources via RAII `AssetHandle` context managers (`with pool.acquire(...)`).
  - The millisecond a handle exits (`__exit__`, with `weakref.finalize` safety net), if
    `active_pins[key] == 0` AND `remaining_uses[key] == 0` (no current holder and no future task
    references this asset), `evict_fn` runs **immediately** (releasing RAM/VRAM/disk) and wakes the
    prefetch scheduler so space-blocked next models/benches start downloading right away.
  - Conversely, if a future task still references the same model or bench (`remaining_uses > 0`),
    it stays resident with zero redundant reload/re-download!
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import os
import shutil
import sys
import threading
import time
from typing import Any, Callable, Generic, Iterator, Literal, Sequence, TypeVar
import weakref

T = TypeVar("T")


def _free_disk_gb(path: str | None = None) -> float:
    probe = path or os.getcwd()
    try:
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        usage = shutil.disk_usage(probe or ".")
        return float(usage.free) / (1024.0 ** 3)
    except OSError:
        return 999.0


def _try_cuda_empty_cache() -> None:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def prewarm_safetensors_pagecache(
    model_dir: str | os.PathLike[str],
    *,
    max_bytes: int | None = None,
    chunk_bytes: int = 4 << 20,
    force_read: bool = False,
    workers: int = 4,
) -> int:
    """Warm `.safetensors` shards into the OS Page Cache (cgroup-safe, zero heap churn).

    Uses cgroup-aware `host_avail_ram_gb()` (skipping prewarm if < 4.0 GiB available so
    containers are never OOM-killed). When `force_read=True` (used for background Group 2+
    models on GCE/overlayfs where `posix_fadvise` is capped or ignored), performs parallel
    `readinto()` across fixed 4 MiB buffers (`<=16 MiB` total heap, 100% kernel-reclaimable
    OS Page Cache) while re-checking available RAM between shards.
    Returns total bytes warmed.
    """
    from pathlib import Path

    root = Path(model_dir)
    if not root.is_dir():
        return 0
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        return 0
    limit = int(max_bytes) if (max_bytes is not None and int(max_bytes) > 0) else None

    def _probe_avail() -> float | None:
        try:
            from velarun.scheduler.gpu import host_avail_ram_gb

            return host_avail_ram_gb()
        except Exception:
            return None

    if limit is None:
        avail_gb = _probe_avail()
        if avail_gb is not None:
            if avail_gb < 4.0:
                return 0
            limit = max(256 << 20, int(avail_gb * float(1024**3) * 0.35))

    has_fadvise = (not force_read) and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED")
    step = max(65536, int(chunk_bytes))

    # Assign per-shard byte caps respecting `limit`
    plan_shards: list[tuple[Path, int]] = []
    planned_b = 0
    for fp in shards:
        try:
            fsize = int(fp.stat().st_size)
        except OSError:
            continue
        if fsize <= 0:
            continue
        to_warm = fsize if limit is None else min(fsize, limit - planned_b)
        if to_warm <= 0:
            break
        plan_shards.append((fp, to_warm))
        planned_b += to_warm
    if not plan_shards:
        return 0

    if has_fadvise:
        warmed = 0
        for fp, to_warm in plan_shards:
            try:
                with open(fp, "rb") as fh:
                    os.posix_fadvise(fh.fileno(), 0, to_warm, os.POSIX_FADV_WILLNEED)
                    warmed += to_warm
            except OSError:
                continue
        return warmed

    def _read_one(item: tuple[Path, int]) -> int:
        fp_i, cap_i = item
        av = _probe_avail()
        if av is not None and av < 5.0:
            return 0
        buf = bytearray(step)
        mv = memoryview(buf)
        got = 0
        try:
            with open(fp_i, "rb") as fh:
                rem = cap_i
                while rem > 0:
                    n = fh.readinto(mv[: min(step, rem)])
                    if not n:
                        break
                    got += int(n)
                    rem -= int(n)
        except OSError:
            pass
        return got

    n_workers = max(1, min(int(workers), len(plan_shards)))
    if n_workers == 1:
        return sum(_read_one(it) for it in plan_shards)
    warmed_tot = 0
    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="vr-pagewarm") as ex:
        for got_b in ex.map(_read_one, plan_shards):
            warmed_tot += int(got_b)
    return warmed_tot


@dataclass
class AssetSpec:
    """Declarative specification for one independently managed model, dataset, or asset."""

    key: str
    kind: Literal["model", "dataset", "asset"] = "asset"
    loader: Callable[[], Any] | None = None
    model_id: str | None = None
    evict_fn: Callable[[Any], None] | None = None
    min_free_disk_gb: float = 8.0
    est_disk_gb: float = 0.0
    disk_probe_dir: str | None = None
    evict_disk: bool = False
    prewarm_pagecache: bool = False
    model_download_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class _AssetRecord:
    spec: AssetSpec
    state: Literal["idle", "loading", "ready", "evicted", "error", "deferred"] = "idle"
    value: Any = None
    error: str | None = None
    prep_s: float = 0.0
    active_pins: int = 0
    remaining_uses: int = 0
    foreground: bool = False
    future: Future[Any] | None = None


class AssetHandle(Generic[T]):
    """RAII smart handle pinning an asset in `AsyncAssetPool`.

    Exiting `with handle:` (or calling `.release()`) atomically decrements `active_pins` and
    `remaining_uses`. When both hit 0, the underlying model/dataset is evicted immediately and
    waiting prefetch downloads wake up right away.
    """

    def __init__(
        self,
        pool: "AsyncAssetPool",
        key: str,
        value: T,
        *,
        prep_s: float = 0.0,
        wait_s: float = 0.0,
        folded_s: float = 0.0,
    ) -> None:
        self._pool = pool
        self.key = key
        self._value: T | None = value
        self.prep_s = float(prep_s)
        self.wait_s = float(wait_s)
        self.folded_s = float(folded_s)
        self._released = False
        self._finalizer = weakref.finalize(self, pool._release_from_finalizer, key)

    @property
    def value(self) -> T:
        if self._released:
            raise RuntimeError(f"Attempted to access released AssetHandle({self.key!r})")
        return self._value  # type: ignore[return-value]

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        """Idempotently release this RAII handle and trigger instant eviction if no future use remains."""
        if self._released:
            return
        self._released = True
        self._value = None
        if self._finalizer.alive:
            self._finalizer.detach()
        self._pool._release_pin(self.key)

    def __enter__(self) -> "AssetHandle[T]":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()


class AsyncAssetPool:
    """Liveness-aware RAII smart-pointer pool with fine-grained concurrent prefetch & instant eviction."""

    def __init__(
        self,
        *,
        max_workers: int = 3,
        lookahead: int = 4,
        max_concurrent_models: int = 1,
        model_resolver: Callable[..., str] | None = None,
        can_prefetch_model_fn: Callable[..., tuple[bool, str, dict[str, Any] | None]] | None = None,
        free_disk_gb_fn: Callable[[str | None], float] | None = None,
        enabled: bool = True,
    ) -> None:
        self.enabled = bool(enabled) and (os.environ.get("VR_ASYNC_PREFETCH", "1").strip() != "0")
        self._max_workers = max(1, int(max_workers))
        self._lookahead = max(1, int(lookahead))
        self._max_concurrent_models = max(1, int(max_concurrent_models))
        self._model_resolver = model_resolver
        self._can_prefetch_model_fn = can_prefetch_model_fn
        self._free_disk_gb_fn = free_disk_gb_fn or _free_disk_gb
        self._pool: ThreadPoolExecutor | None = None
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._records: dict[str, _AssetRecord] = {}
        self._prefetch_order: deque[str] = deque()
        self._evicted_keys: list[str] = []
        self._model_prefetch_paused: bool = False
        self._model_prefetch_allow_keys: set[str] = set()
        self._ready_listeners: dict[str, list[Callable[[str, Any], None]]] = {}
        self._total_prep_s = 0.0
        self._total_wait_s = 0.0
        self._total_folded_s = 0.0
        self._acquires = 0
        self._closed = False

    def __enter__(self) -> "AsyncAssetPool":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _ensure_pool_locked(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="vr-asset-pf")
        return self._pool

    def register(self, spec: AssetSpec, *, overwrite: bool = False) -> AssetSpec:
        """Register an asset definition (model, dataset, or custom asset)."""
        with self._lock:
            if spec.key in self._records and not overwrite:
                rec = self._records[spec.key]
                rec.spec = spec
                return spec
            self._records[spec.key] = _AssetRecord(spec=spec)
            return spec

    def plan(self, tasks_asset_keys: Sequence[Sequence[str]]) -> dict[str, int]:
        """Declare the upcoming task sequence so liveness counts & prefetch priority are exact.

        Returns the computed `{asset_key: remaining_uses}` map and immediately starts background
        prefetching up to `lookahead` upcoming assets whose disk/resource budgets are satisfied.
        """
        counts: dict[str, int] = {}
        order: list[str] = []
        seen: set[str] = set()
        for task_keys in tasks_asset_keys:
            for k in task_keys:
                counts[k] = counts.get(k, 0) + 1
                if k not in seen:
                    seen.add(k)
                    order.append(k)

        with self._cv:
            for k, cnt in counts.items():
                if k not in self._records:
                    raise KeyError(f"Asset {k!r} in plan() was not registered via pool.register()")
                self._records[k].remaining_uses += int(cnt)
            for k in order:
                if k not in self._prefetch_order:
                    self._prefetch_order.append(k)
            self._schedule_prefetches_locked()
        return dict(counts)

    def add_future_use(self, key: str, count: int = 1) -> None:
        """Dynamically add future references to an asset and wake prefetching."""
        with self._cv:
            if key not in self._records:
                raise KeyError(f"Unknown asset key: {key!r}")
            self._records[key].remaining_uses += max(0, int(count))
            if key not in self._prefetch_order:
                self._prefetch_order.append(key)
            self._schedule_prefetches_locked()

    def pause_model_prefetch(self, *, allow_keys: Sequence[str] | set[str] | None = None) -> None:
        """Pause background prefetching of upcoming models (except optional `allow_keys`).

        Foreground `acquire()` calls and non-model assets (datasets, etc.) are unaffected.
        """
        with self._cv:
            self._model_prefetch_paused = True
            self._model_prefetch_allow_keys = set(allow_keys or ())

    def resume_model_prefetch(self) -> int:
        """Resume background prefetching of queued models and immediately wake eligible slots."""
        with self._cv:
            self._model_prefetch_paused = False
            self._model_prefetch_allow_keys.clear()
            started = self._schedule_prefetches_locked()
            self._cv.notify_all()
            return started

    def has_key(self, key: str) -> bool:
        with self._lock:
            return key in self._records

    def peek_value(self, key: str) -> Any | None:
        """Return cached asset value if already resident (non-blocking, does not pin or consume uses)."""
        with self._lock:
            rec = self._records.get(key)
            if rec is not None and rec.state == "ready":
                return rec.value
            return None

    def on_asset_ready(self, key: str, callback: Callable[[str, Any], None]) -> None:
        """Register a one-shot callback invoked outside the pool lock when `key` reaches `ready`."""
        immediate_val: Any = None
        fire_now = False
        with self._lock:
            rec = self._records.get(key)
            if rec is not None and rec.state == "ready":
                immediate_val = rec.value
                fire_now = True
            else:
                self._ready_listeners.setdefault(key, []).append(callback)
        if fire_now:
            try:
                callback(key, immediate_val)
            except Exception:
                pass

    def _wake_deferred_locked(self) -> None:
        for r in self._records.values():
            if r.state == "deferred":
                r.state = "idle"

    def drop_future_use(self, key: str, count: int = 1) -> bool:
        """Drop cancelled/skipped future uses; evicts immediately if pins==0 and remaining==0."""
        detached: tuple[AssetSpec, Any] | None = None
        with self._cv:
            rec = self._records.get(key)
            if rec is None:
                return False
            rec.remaining_uses = max(0, rec.remaining_uses - max(0, int(count)))
            if rec.active_pins == 0 and rec.remaining_uses == 0:
                detached = self._detach_for_eviction_locked(rec)
        if detached is not None:
            self._run_eviction_unlocked(*detached)
            with self._cv:
                self._wake_deferred_locked()
                self._schedule_prefetches_locked()
                self._cv.notify_all()
            return True
        return False

    def _has_budget_for_locked(self, spec: AssetSpec) -> tuple[bool, str]:
        """Fast lock-safe local disk check (remote HTTP model size checks run outside lock in worker)."""
        free_gb = float(self._free_disk_gb_fn(spec.disk_probe_dir))
        # Reserve `est_disk_gb` for all currently in-flight concurrent downloads so we never overcommit disk!
        in_flight_gb = sum(
            float(r.spec.est_disk_gb)
            for r in self._records.values()
            if r.state == "loading" and r.spec.key != spec.key
        )
        effective_free_gb = free_gb - in_flight_gb
        needed_gb = float(spec.min_free_disk_gb) + float(spec.est_disk_gb)
        if needed_gb > 0.0 and effective_free_gb < needed_gb:
            return False, f"disk({effective_free_gb:.1f}G<{needed_gb:.1f}G)"
        return True, "ok"

    def _load_asset_value(self, spec: AssetSpec) -> Any:
        already_cached = False
        if spec.loader is not None:
            val = spec.loader()
        elif spec.kind == "model" and spec.model_id:
            if os.path.isdir(spec.model_id):
                already_cached = True
            elif self._model_resolver is None:
                try:
                    from velarun.models.download import cached_snapshot

                    already_cached = cached_snapshot(spec.model_id) is not None
                except Exception:
                    already_cached = False
            if not already_cached and self._model_resolver is None:
                try:
                    from velarun.logging import runlog as _rl

                    _rl.atomic_print(f"[prefetch] downloading {spec.key} ...")
                except Exception:
                    pass
            dl_kw = {"quiet": True, **dict(spec.model_download_kwargs)}
            t_res0 = time.monotonic()
            if self._model_resolver is not None:
                val = str(self._model_resolver(spec.model_id, **dl_kw))
                if (time.monotonic() - t_res0) < 1.0 and os.path.isdir(val):
                    already_cached = True
            else:
                from velarun.models.download import resolve_model_path

                val = str(resolve_model_path(spec.model_id, **dl_kw))
        else:
            raise ValueError(f"AssetSpec({spec.key!r}) has neither `loader` nor `model_id`")
        # Freshly downloaded shards are already hot in OS PageCache from writing them; for already-cached
        # upcoming models, fire a non-blocking parallel PageCache prewarm thread (never blocking Group 1!).
        if (
            already_cached
            and spec.prewarm_pagecache
            and spec.kind == "model"
            and isinstance(val, str)
            and os.path.isdir(val)
        ):
            def _bg_warm(p_dir: str = val) -> None:
                try:
                    prewarm_safetensors_pagecache(p_dir, force_read=True, workers=4)
                except Exception:
                    pass

            threading.Thread(target=_bg_warm, name="vr-pagewarm-bg", daemon=True).start()
        return val

    def _worker_load(self, key: str) -> Any:
        with self._lock:
            rec = self._records.get(key)
            if rec is None:
                return None
            spec = rec.spec
            should_probe_budget = (
                spec.kind == "model"
                and bool(spec.model_id)
                and self._can_prefetch_model_fn is not None
                and (not rec.foreground)
                and rec.active_pins == 0
            )

        # Run potentially blocking HTTP `can_prefetch_model_fn` completely OUTSIDE `self._lock`!
        if should_probe_budget and self._can_prefetch_model_fn is not None and spec.model_id:
            try:
                ok_budget, _reason, _ = self._can_prefetch_model_fn(spec.model_id)
            except Exception:
                ok_budget = True
            if not ok_budget:
                with self._cv:
                    # If a consumer arrived and pinned this asset while we probed, proceed with loading!
                    if rec.active_pins == 0 and not rec.foreground:
                        rec.state = "deferred"
                        rec.future = None
                        self._schedule_prefetches_locked()
                        self._cv.notify_all()
                        return None

        t0 = time.monotonic()
        try:
            val = self._load_asset_value(spec)
            dt = max(0.0, time.monotonic() - t0)
            detached: tuple[AssetSpec, Any] | None = None
            ready_cbs: list[Callable[[str, Any], None]] = []
            with self._cv:
                rec.value = val
                rec.prep_s = dt
                rec.error = None
                rec.state = "ready"
                rec.foreground = False
                rec.future = None
                # If all future references were cancelled while downloading, detach for immediate eviction!
                if rec.active_pins == 0 and rec.remaining_uses == 0:
                    detached = self._detach_for_eviction_locked(rec)
                    self._ready_listeners.pop(key, None)
                else:
                    ready_cbs = self._ready_listeners.pop(key, [])
                    # Always wake queued models/assets once a worker slot or model download slot frees up!
                    self._schedule_prefetches_locked()
                    self._cv.notify_all()
            for cb in ready_cbs:
                try:
                    cb(key, val)
                except Exception:
                    pass
            if detached is not None:
                self._run_eviction_unlocked(*detached)
                with self._cv:
                    self._wake_deferred_locked()
                    self._schedule_prefetches_locked()
                    self._cv.notify_all()
            try:
                from velarun.logging import runlog as _rl

                _rl.atomic_print(_rl.ok(f"[prefetch] {spec.kind} {key} ready ({dt:.1f}s)"))
            except Exception:
                pass
            return val
        except Exception as exc:
            dt = max(0.0, time.monotonic() - t0)
            err_msg = f"{type(exc).__name__}: {exc}"
            with self._cv:
                rec.error = err_msg
                rec.prep_s = dt
                rec.state = "error"
                rec.foreground = False
                rec.future = None
                self._schedule_prefetches_locked()
                self._cv.notify_all()
            try:
                from velarun.logging import runlog as _rl

                _rl.atomic_print(_rl.fail(f"[prefetch] {spec.kind} {key}: {err_msg}"), file=sys.stderr)
            except Exception:
                pass
            raise

    def _schedule_prefetches_locked(self) -> int:
        if not self.enabled or self._closed:
            return 0
        started = 0
        in_flight = sum(1 for r in self._records.values() if r.state == "loading")
        models_in_flight = sum(
            1 for r in self._records.values() if r.state == "loading" and r.spec.kind == "model"
        )
        for key in list(self._prefetch_order):
            if in_flight >= self._lookahead:
                break
            rec = self._records.get(key)
            if rec is None or rec.remaining_uses <= 0:
                continue
            if rec.state in ("ready", "loading", "error", "deferred"):
                continue
            if (
                rec.spec.kind == "model"
                and self._model_prefetch_paused
                and key not in self._model_prefetch_allow_keys
            ):
                continue
            if rec.spec.kind == "model" and models_in_flight >= self._max_concurrent_models:
                # Never let a future stage's multi-GB model contend for bandwidth with the active model!
                continue
            ok, _reason = self._has_budget_for_locked(rec.spec)
            if not ok:
                # Blocked on disk/RAM right now; will automatically wake up as soon as an earlier
                # asset's RAII handle exits and triggers eviction!
                continue
            pool = self._ensure_pool_locked()
            rec.state = "loading"
            rec.foreground = False
            rec.error = None
            rec.future = pool.submit(self._worker_load, key)
            in_flight += 1
            if rec.spec.kind == "model":
                models_in_flight += 1
            started += 1
        return started

    def _detach_for_eviction_locked(self, rec: _AssetRecord) -> tuple[AssetSpec, Any] | None:
        if rec.state != "ready":
            return None
        val = rec.value
        spec = rec.spec
        rec.value = None
        rec.state = "evicted"
        self._evicted_keys.append(spec.key)
        return spec, val

    @staticmethod
    def _run_eviction_unlocked(spec: AssetSpec, val: Any) -> None:
        try:
            if spec.evict_fn is not None:
                spec.evict_fn(val)
            elif spec.evict_disk and isinstance(val, (str, os.PathLike)):
                val_s = os.fspath(val)
                if spec.kind == "model":
                    from velarun.models.download import (
                        evict_hf_model_cache,
                        resolve_hf_model_cache_root,
                    )

                    # HF `resolve_model_path()` returns `.../hub/models--<org>--<repo>/snapshots/<rev>`,
                    # which holds symlinks only while real multi-GB weights live in sibling `blobs/`.
                    # Walk up to `models--*` and evict the full repo cache (no-op on local dev machines!).
                    hf_root = resolve_hf_model_cache_root(val_s)
                    if hf_root is not None:
                        evict_hf_model_cache(hf_root, tag="[prefetch-raii]")
                    elif os.path.exists(val_s):
                        if os.path.isdir(val_s):
                            shutil.rmtree(val_s, ignore_errors=True)
                        else:
                            try:
                                os.remove(val_s)
                            except OSError:
                                pass
                elif os.path.exists(val_s):
                    if os.path.isdir(val_s):
                        shutil.rmtree(val_s, ignore_errors=True)
                    else:
                        try:
                            os.remove(val_s)
                        except OSError:
                            pass
            del val
            gc.collect()
            if spec.kind == "model":
                _try_cuda_empty_cache()
        except Exception:
            pass

    def _evict_locked(self, rec: _AssetRecord) -> bool:
        detached = self._detach_for_eviction_locked(rec)
        if detached is None:
            return False
        self._run_eviction_unlocked(*detached)
        return True

    def _release_pin(self, key: str) -> None:
        detached: tuple[AssetSpec, Any] | None = None
        with self._cv:
            rec = self._records.get(key)
            if rec is None:
                return
            rec.active_pins = max(0, rec.active_pins - 1)
            rec.remaining_uses = max(0, rec.remaining_uses - 1)
            if rec.active_pins == 0 and rec.remaining_uses == 0:
                detached = self._detach_for_eviction_locked(rec)
        if detached is not None:
            # Run potentially slow evict_fn / rmtree / gc.collect OUTSIDE `self._lock`!
            self._run_eviction_unlocked(*detached)
            with self._cv:
                self._wake_deferred_locked()
                # Instantly unblock any space-constrained upcoming model/bench prefetch!
                self._schedule_prefetches_locked()
                self._cv.notify_all()

    def _release_from_finalizer(self, key: str) -> None:
        try:
            self._release_pin(key)
        except Exception:
            pass

    def acquire(self, key: str, *, timeout: float | None = None) -> AssetHandle[Any]:
        """Acquire an RAII smart handle for `key`, waiting only for any remaining prefetch tail."""
        t_wait0 = time.monotonic()
        with self._cv:
            rec = self._records.get(key)
            if rec is None:
                raise KeyError(f"Unknown asset key: {key!r}")
            # Pin immediately so concurrent eviction cannot touch it while we wait or use it
            rec.active_pins += 1
            rec.foreground = True
            if rec.remaining_uses < rec.active_pins:
                rec.remaining_uses = rec.active_pins
            was_prefetched = rec.state in ("ready", "loading")
            if rec.state in ("idle", "evicted", "error", "deferred"):
                # Kick off load now (foreground fallback if budget previously blocked background prefetch)
                pool = self._ensure_pool_locked()
                rec.state = "loading"
                rec.error = None
                rec.future = pool.submit(self._worker_load, key)

            deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
            while rec.state == "loading":
                rem = None if deadline is None else max(0.0, deadline - time.monotonic())
                if deadline is not None and rem <= 0.0:
                    rec.active_pins = max(0, rec.active_pins - 1)
                    raise TimeoutError(f"Timed out waiting for asset {key!r}")
                self._cv.wait(timeout=rem)

            # Edge case: worker deferred right before foreground pin took effect -> immediately relaunch
            if rec.state == "deferred":
                pool = self._ensure_pool_locked()
                rec.state = "loading"
                rec.error = None
                rec.future = pool.submit(self._worker_load, key)
                while rec.state == "loading":
                    rem = None if deadline is None else max(0.0, deadline - time.monotonic())
                    if deadline is not None and rem <= 0.0:
                        rec.active_pins = max(0, rec.active_pins - 1)
                        raise TimeoutError(f"Timed out waiting for asset {key!r}")
                    self._cv.wait(timeout=rem)

            if rec.state == "error":
                err_msg = rec.error or "unknown error"
                rec.active_pins = max(0, rec.active_pins - 1)
                rec.remaining_uses = max(0, rec.remaining_uses - 1)
                raise RuntimeError(f"Asset load failed for {key!r}: {err_msg}")

            val = rec.value
            prep_s = float(rec.prep_s)
            wait_s = max(0.0, time.monotonic() - t_wait0)
            folded_s = max(0.0, prep_s - wait_s) if was_prefetched else 0.0
            self._acquires += 1
            self._total_prep_s += prep_s
            self._total_wait_s += wait_s
            self._total_folded_s += folded_s
            self._publish_autoprof_locked()
            # Ensure subsequent lookahead assets start immediately while this consumer runs!
            self._schedule_prefetches_locked()

        return AssetHandle(
            self,
            key,
            val,
            prep_s=round(prep_s, 3),
            wait_s=round(wait_s, 3),
            folded_s=round(folded_s, 3),
        )

    @contextmanager
    def acquire_many(self, *keys: str, timeout: float | None = None) -> Iterator[tuple[AssetHandle[Any], ...]]:
        """Acquire multiple RAII handles together and guarantee deterministic release on scope exit."""
        handles: list[AssetHandle[Any]] = []
        try:
            for k in keys:
                handles.append(self.acquire(k, timeout=timeout))
            yield tuple(handles)
        finally:
            for h in reversed(handles):
                h.release()

    def is_resident(self, key: str) -> bool:
        with self._lock:
            rec = self._records.get(key)
            return bool(rec is not None and rec.state == "ready")

    def is_evicted(self, key: str) -> bool:
        with self._lock:
            rec = self._records.get(key)
            return bool(rec is not None and rec.state == "evicted")

    def remaining_uses(self, key: str) -> int:
        with self._lock:
            rec = self._records.get(key)
            return int(rec.remaining_uses) if rec is not None else 0

    def _publish_autoprof_locked(self) -> None:
        try:
            from velarun.profiler.autoprof import record_metric

            record_metric(
                "prefetch",
                {
                    "acquires": int(self._acquires),
                    "total_prep_s": round(self._total_prep_s, 2),
                    "total_folded_s": round(self._total_folded_s, 2),
                    "total_wait_s": round(self._total_wait_s, 2),
                    "evicted": len(self._evicted_keys),
                    "overlapped": bool(self.enabled and self._total_folded_s > 0.0),
                },
            )
        except Exception:
            pass

    def stats(self) -> dict[str, Any]:
        with self._lock:
            resident = [k for k, r in self._records.items() if r.state == "ready"]
            loading = [k for k, r in self._records.items() if r.state == "loading"]
            return {
                "enabled": self.enabled,
                "acquires": int(self._acquires),
                "total_prep_s": round(self._total_prep_s, 2),
                "total_folded_s": round(self._total_folded_s, 2),
                "total_wait_s": round(self._total_wait_s, 2),
                "evicted": len(self._evicted_keys),
                "overlapped": bool(self.enabled and self._total_folded_s > 0.0),
                "resident_keys": resident,
                "loading_keys": loading,
                "evicted_keys": list(self._evicted_keys),
            }

    def close(self) -> None:
        to_evict: list[tuple[AssetSpec, Any]] = []
        with self._cv:
            self._closed = True
            self._ready_listeners.clear()
            pool = self._pool
            self._pool = None
            for rec in self._records.values():
                if rec.future is not None:
                    rec.future.cancel()
                    rec.future = None
                if rec.state == "ready":
                    detached = self._detach_for_eviction_locked(rec)
                    if detached is not None:
                        to_evict.append(detached)
            self._cv.notify_all()
        for spec, val in to_evict:
            self._run_eviction_unlocked(spec, val)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------------
# Stage-level convenience facade built directly on top of RAII `AsyncAssetPool`
# ---------------------------------------------------------------------------


@dataclass
class StagePrefetchSpec:
    """Declarative preparation specification for a pipeline stage (backed by `AsyncAssetPool`)."""

    stage_id: str
    model_id: str | None = None
    dataset_fn: Callable[[], Any] | None = None
    dataset_key: str | None = None
    assets: dict[str, Callable[[], Any]] = field(default_factory=dict)
    evict_fns: dict[str, Callable[[Any], None]] = field(default_factory=dict)
    min_free_disk_gb: float = 8.0
    disk_probe_dir: str | None = None
    prewarm_pagecache: bool = False
    model_download_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class PrefetchResult:
    """Resolved outputs and timing breakdown for a stage backed by RAII `AssetHandle`s."""

    stage_id: str
    model_path: str | None = None
    dataset: Any = None
    assets: dict[str, Any] = field(default_factory=dict)
    prep_s: float = 0.0
    wait_s: float = 0.0
    folded_s: float = 0.0
    skipped_reason: str | None = None
    error: str | None = None
    _handles: list[AssetHandle[Any]] = field(default_factory=list, repr=False)

    def release(self) -> None:
        """Release all underlying RAII handles (triggers instant eviction if no future stage uses them)."""
        for h in reversed(self._handles):
            h.release()
        self._handles.clear()


class AsyncStagePrefetcher:
    """Stage-level facade over `AsyncAssetPool` preserving fine-grained RAII model/dataset reuse."""

    def __init__(
        self,
        *,
        max_workers: int = 3,
        max_concurrent_models: int = 1,
        model_resolver: Callable[..., str] | None = None,
        can_prefetch_model_fn: Callable[..., tuple[bool, str, dict[str, Any] | None]] | None = None,
        enabled: bool = True,
    ) -> None:
        self.pool = AsyncAssetPool(
            max_workers=max_workers,
            max_concurrent_models=max_concurrent_models,
            model_resolver=model_resolver,
            can_prefetch_model_fn=can_prefetch_model_fn,
            enabled=enabled,
        )
        self._stage_keys: dict[str, list[tuple[str, str]]] = {}

    def __enter__(self) -> "AsyncStagePrefetcher":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _register_stage_assets(self, spec: StagePrefetchSpec) -> list[tuple[str, str]]:
        keys: list[tuple[str, str]] = []
        if spec.model_id:
            mk = f"model:{spec.model_id}"
            self.pool.register(
                AssetSpec(
                    key=mk,
                    kind="model",
                    model_id=spec.model_id,
                    evict_fn=spec.evict_fns.get("model"),
                    min_free_disk_gb=spec.min_free_disk_gb,
                    disk_probe_dir=spec.disk_probe_dir,
                    prewarm_pagecache=spec.prewarm_pagecache,
                    model_download_kwargs=dict(spec.model_download_kwargs),
                )
            )
            keys.append(("__model__", mk))
        if spec.dataset_fn is not None:
            dk = f"dataset:{spec.dataset_key or spec.stage_id}"
            self.pool.register(
                AssetSpec(
                    key=dk,
                    kind="dataset",
                    loader=spec.dataset_fn,
                    evict_fn=spec.evict_fns.get("dataset"),
                    min_free_disk_gb=spec.min_free_disk_gb,
                    disk_probe_dir=spec.disk_probe_dir,
                )
            )
            keys.append(("__dataset__", dk))
        for name, fn in spec.assets.items():
            ak = f"asset:{spec.stage_id}:{name}"
            self.pool.register(
                AssetSpec(
                    key=ak,
                    kind="asset",
                    loader=fn,
                    evict_fn=spec.evict_fns.get(name),
                    min_free_disk_gb=spec.min_free_disk_gb,
                    disk_probe_dir=spec.disk_probe_dir,
                )
            )
            keys.append((name, ak))
        self._stage_keys[spec.stage_id] = keys
        return keys

    def plan_stages(self, specs: Sequence[StagePrefetchSpec]) -> None:
        """Pre-register and liveness-plan all upcoming stages for cross-stage reuse & instant eviction."""
        task_key_lists: list[list[str]] = []
        for sp in specs:
            pairs = self._register_stage_assets(sp)
            task_key_lists.append([k for _, k in pairs])
        self.pool.plan(task_key_lists)

    def pause_model_prefetch(self, *, allow_keys: Sequence[str] | set[str] | None = None) -> None:
        """Pause background prefetching of upcoming model weights (except optional `allow_keys`)."""
        self.pool.pause_model_prefetch(allow_keys=allow_keys)

    def resume_model_prefetch(self) -> int:
        """Resume background prefetching of upcoming model weights."""
        return self.pool.resume_model_prefetch()

    def peek_model_path(self, model_id: str) -> str | None:
        """Return prefetched local path for `model_id` if already resident (non-blocking)."""
        val = self.pool.peek_value(f"model:{model_id}")
        return str(val) if val else None

    def prefetch(self, spec: StagePrefetchSpec) -> bool:
        pairs = self._register_stage_assets(spec)
        for _, k in pairs:
            self.pool.add_future_use(k, 1)
        return self.pool.enabled

    def get(
        self,
        stage_id: str,
        *,
        spec: StagePrefetchSpec | None = None,
        timeout: float | None = None,
        raise_on_error: bool = True,
    ) -> PrefetchResult:
        pairs = self._stage_keys.get(stage_id)
        if pairs is None:
            if spec is None:
                raise KeyError(f"Unknown stage_id={stage_id!r}")
            pairs = self._register_stage_assets(spec)
        res = PrefetchResult(stage_id=stage_id)
        handles: list[AssetHandle[Any]] = []
        try:
            for slot, key in pairs:
                h = self.pool.acquire(key, timeout=timeout)
                handles.append(h)
                res.prep_s += h.prep_s
                res.wait_s += h.wait_s
                res.folded_s += h.folded_s
                if slot == "__model__":
                    res.model_path = h.value
                elif slot == "__dataset__":
                    res.dataset = h.value
                else:
                    res.assets[slot] = h.value
            res._handles = handles
        except Exception as exc:
            for h in reversed(handles):
                h.release()
            res.error = f"{type(exc).__name__}: {exc}"
            if raise_on_error:
                raise
        return res

    def stats(self) -> dict[str, Any]:
        return self.pool.stats()

    def close(self) -> None:
        self.pool.close()
