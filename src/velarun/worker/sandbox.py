"""Process-local Zero-Trust RAII primitives for research probes and white-box interventions.

Zero external dependencies (pure Python stdlib + optional PyTorch/NumPy tensor byte accounting;
ZERO coupling to `celeris` or any inference engine):

  - `scoped_patch(obj, attr, value)`: safely patches an instance method or module attribute and
    restores it cleanly on exit using `delattr` when the attribute was NOT originally in
    `obj.__dict__` — eliminating the bound-method self-reference cycle leak
    (`cache -> __dict__ -> bound_method -> cache`) that pins GPU caches in VRAM!
  - `ScopedPatchGroup`: `ExitStack`-style composable multi-site patch manager with LIFO unwind.
  - `ScopedHookGroup` / `scoped_hooks()`: deterministic `register_*_hook` manager guaranteeing
    `.remove()` on normal exit or exception.
  - `ByteBudgetCache`: hard byte-capped + entry-capped LRU cache (`OrderedDict`) for CPU/GPU
    tensor or state caching, automatically evicting oldest entries on `put()` and releasing +
    calling `trim_host_heap()` (`malloc_trim(0)`) on context exit.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack, contextmanager
import gc
import os
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Generic, Iterator, Literal, Sequence, TypeVar
import warnings
import weakref

from velarun.worker.torch_guard import trim_host_heap

K = TypeVar("K")
V = TypeVar("V")

_MISSING = object()


def _strict_leak_guard_enabled() -> bool:
    return os.environ.get("VR_STRICT_LEAK_GUARD", "").strip().lower() in ("1", "true", "yes")


def _emit_leak_warning(msg: str) -> None:
    if _strict_leak_guard_enabled():
        warnings.warn(f"[LEAK_GUARD] {msg}", ResourceWarning, stacklevel=3)
    else:
        try:
            print(f"[velarun][LEAK_GUARD] {msg}", file=sys.stderr, flush=True)
        except Exception:
            pass


def _object_has_own_attr(obj: Any, attr: str) -> tuple[bool, Any]:
    """Check whether `attr` lives directly on `obj.__dict__` (not inherited from class)."""
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        if attr in d:
            return True, d[attr]
        return False, _MISSING
    # Fallback for __slots__ objects without __dict__
    val = getattr(obj, attr, _MISSING)
    return (val is not _MISSING), val


def _restore_attr(obj: Any, attr: str, had_own: bool, orig_val: Any) -> None:
    """Restore an attribute without creating bound-method self-reference cycles."""
    if had_own:
        try:
            setattr(obj, attr, orig_val)
            return
        except Exception:
            d = getattr(obj, "__dict__", None)
            if isinstance(d, dict):
                d[attr] = orig_val
            return
    # Was NOT originally in obj.__dict__ (e.g., an inherited method on a DynamicCache instance):
    # MUST delete from instance __dict__ instead of assigning a bound method back!
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        d.pop(attr, None)
        return
    try:
        delattr(obj, attr)
    except Exception:
        pass


@contextmanager
def scoped_patch(obj: Any, attr: str, value: Any) -> Iterator[Any]:
    """RAII context manager safely patching `obj.<attr> = value` with cycle-free restore.

    Yields the previous attribute value (from `getattr(obj, attr, None)` so callers can wrap
    inherited methods like `orig_fn`), while restoring via `delattr`/`__dict__.pop` on exit
    if `attr` was NOT originally owned in `obj.__dict__`.
    """
    had_own, orig_own = _object_has_own_attr(obj, attr)
    prev_val = orig_own if had_own else getattr(obj, attr, None)
    setattr(obj, attr, value)
    try:
        yield prev_val
    finally:
        _restore_attr(obj, attr, had_own, orig_own)


class ScopedPatchGroup:
    """RAII group managing multiple attribute/method patches with deterministic LIFO restore."""

    def __init__(self) -> None:
        self._records: list[tuple[Any, str, bool, Any]] = []

    def patch(self, obj: Any, attr: str, value: Any) -> Any:
        """Patch `obj.<attr> = value` and return previous attribute value (safe for wrapping)."""
        had_own, orig_own = _object_has_own_attr(obj, attr)
        prev_val = orig_own if had_own else getattr(obj, attr, None)
        setattr(obj, attr, value)
        self._records.append((obj, attr, had_own, orig_own))
        return prev_val

    def wrap(self, obj: Any, attr: str, wrapper_factory: Callable[[Any], Any]) -> Any:
        """Fetch current `obj.<attr>`, build `wrapper_factory(orig)`, and install cycle-free."""
        had_own, orig_own = _object_has_own_attr(obj, attr)
        prev_val = orig_own if had_own else getattr(obj, attr, None)
        wrapped = wrapper_factory(prev_val)
        setattr(obj, attr, wrapped)
        self._records.append((obj, attr, had_own, orig_own))
        return wrapped

    def restore_all(self) -> int:
        """Restore all installed patches in reverse (LIFO) order. Idempotent."""
        n = len(self._records)
        while self._records:
            obj, attr, had_own, orig_own = self._records.pop()
            _restore_attr(obj, attr, had_own, orig_own)
        return n

    def __len__(self) -> int:
        return len(self._records)

    def __enter__(self) -> "ScopedPatchGroup":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.restore_all()

    def __del__(self) -> None:
        if getattr(self, "_records", None):
            _emit_leak_warning(
                f"ScopedPatchGroup garbage-collected with {len(self._records)} active patch(es)! "
                "Always use `with ScopedPatchGroup() as pg:`."
            )
            try:
                self.restore_all()
            except Exception:
                pass


class ScopedHookGroup:
    """RAII container managing PyTorch `register_*_hook` handles with guaranteed `.remove()`."""

    def __init__(self) -> None:
        self._handles: list[Any] = []

    def add_handle(self, handle: Any) -> Any:
        """Register an existing RemovableHandle (any object with `.remove()`)."""
        if handle is not None:
            self._handles.append(handle)
        return handle

    def add(
        self,
        module: Any,
        hook_fn: Callable[..., Any],
        *,
        kind: Literal["forward", "forward_pre", "full_backward", "backward_pre"] = "forward",
        with_kwargs: bool = False,
    ) -> Any:
        """Attach a hook onto `module` and track its handle for deterministic cleanup."""
        reg_name = {
            "forward": "register_forward_hook",
            "forward_pre": "register_forward_pre_hook",
            "full_backward": "register_full_backward_hook",
            "backward_pre": "register_full_backward_pre_hook",
        }.get(kind)
        if reg_name is None:
            raise ValueError(f"Unsupported hook kind={kind!r}")
        reg_fn = getattr(module, reg_name)
        if with_kwargs and kind in ("forward", "forward_pre"):
            handle = reg_fn(hook_fn, with_kwargs=True)
        else:
            handle = reg_fn(hook_fn)
        self._handles.append(handle)
        return handle

    def remove_all(self) -> int:
        """Remove all tracked hooks in LIFO order. Idempotent."""
        n = len(self._handles)
        while self._handles:
            h = self._handles.pop()
            rem = getattr(h, "remove", None)
            if callable(rem):
                try:
                    rem()
                except Exception:
                    pass
        return n

    def __len__(self) -> int:
        return len(self._handles)

    def __enter__(self) -> "ScopedHookGroup":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.remove_all()

    def __del__(self) -> None:
        if getattr(self, "_handles", None):
            _emit_leak_warning(
                f"ScopedHookGroup garbage-collected with {len(self._handles)} active hook(s)! "
                "Always use `with ScopedHookGroup() as hg:`."
            )
            try:
                self.remove_all()
            except Exception:
                pass


@contextmanager
def scoped_hooks() -> Iterator[ScopedHookGroup]:
    """Context manager yielding a `ScopedHookGroup` that removes all attached hooks on exit."""
    grp = ScopedHookGroup()
    try:
        yield grp
    finally:
        grp.remove_all()


def estimate_object_nbytes(obj: Any, *, _max_depth: int = 8) -> int:
    """Recursively estimate tensor/buffer memory footprint in bytes (zero engine coupling).

    Deduplicates visited objects (by `id`) and tensor storage pointers (`data_ptr()`) so
    views/slices sharing one storage are never double-counted. Supports PyTorch tensors,
    NumPy arrays, `bytes`/`bytearray`/`memoryview`, standard containers, and arbitrary
    cache objects exposing `.layers`, `.key_cache`, `.value_cache`, `.recurrent_states`,
    `.conv_states`, `.states`, etc.
    """
    seen_ids: set[int] = set()
    seen_ptrs: set[tuple[int, int]] = set()

    def _walk(x: Any, depth: int) -> int:
        if x is None or depth > _max_depth:
            return 0
        oid = id(x)
        if oid in seen_ids:
            return 0
        seen_ids.add(oid)

        # Duck-typed PyTorch Tensor (works without importing torch!)
        if hasattr(x, "numel") and hasattr(x, "element_size") and callable(x.numel) and callable(x.element_size):
            try:
                nb = int(x.numel()) * int(x.element_size())
                if nb <= 0:
                    return 0
                dptr_fn = getattr(x, "data_ptr", None)
                if callable(dptr_fn):
                    ptr_key = (int(dptr_fn()), nb)
                    if ptr_key in seen_ptrs:
                        return 0
                    seen_ptrs.add(ptr_key)
                return nb
            except Exception:
                return 0

        # Duck-typed NumPy ndarray / memoryview / bytes
        if isinstance(x, (bytes, bytearray, memoryview)):
            return len(x)
        nbytes_attr = getattr(x, "nbytes", None)
        if isinstance(nbytes_attr, int) and not isinstance(x, bool):
            return max(0, int(nbytes_attr))

        # Standard containers
        if isinstance(x, dict):
            return sum(_walk(v, depth + 1) for v in x.values())
        if isinstance(x, (list, tuple, set, frozenset)):
            return sum(_walk(v, depth + 1) for v in x)

        # Generic cache / dataclass / nn-state containers (duck-typed, zero celeris/HF import!)
        total = 0
        for attr in (
            "layers",
            "key_cache",
            "value_cache",
            "keys",
            "values",
            "recurrent_states",
            "conv_states",
            "states",
            "state",
            "conv_state",
            "ssm_state",
            "ffn_state",
            "recurrent_state",
        ):
            sub = getattr(x, attr, None)
            if sub is not None:
                total += _walk(sub, depth + 1)
        if total == 0:
            d = getattr(x, "__dict__", None)
            if isinstance(d, dict) and d:
                total += sum(_walk(v, depth + 1) for v in d.values())
        return total

    return int(_walk(obj, 0))


class ProcessMemoryGC:
    """Process-wide automatic GC governor coordinating ALL `ByteBudgetCache` instances.

    Continuously scales its budget from live Host RAM (zero hardcoded VM tiers) so multiple
    probe arms or modules sharing a process can never gang up to exhaust Host RAM.
    """

    def __init__(
        self,
        *,
        budget_bytes: int | None = None,
        budget_fraction: float = 0.30,
        min_headroom_gb: float = 4.0,
        avail_ram_probe: Callable[[], float | None] | None = None,
        total_ram_probe: Callable[[], float] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._explicit_budget_bytes: int | None = (
            max(0, int(budget_bytes)) if budget_bytes is not None else None
        )
        self._budget_fraction = max(0.05, min(0.80, float(budget_fraction)))
        self._min_headroom_gb = max(0.5, float(min_headroom_gb))
        self._avail_probe = avail_ram_probe
        self._total_probe = total_ram_probe
        self._caches: "list[weakref.ReferenceType[Any]]" = []
        self.gc_runs: int = 0
        self.gc_evictions: int = 0
        self.gc_reclaimed_bytes: int = 0

    def set_budget_bytes(self, budget_bytes: int | None) -> None:
        with self._lock:
            self._explicit_budget_bytes = (
                max(0, int(budget_bytes)) if budget_bytes is not None else None
            )

    def _effective_limits(self) -> tuple[int, int, int]:
        avail_gb = None
        if self._avail_probe is not None:
            avail_gb = self._avail_probe()
        else:
            try:
                from velarun.scheduler.gpu import host_avail_ram_gb

                avail_gb = host_avail_ram_gb()
            except Exception:
                avail_gb = None

        total_gb = 0.0
        if self._total_probe is not None:
            total_gb = float(self._total_probe() or 0.0)
        else:
            try:
                from velarun.host.detect import ram_gb

                total_gb = float(ram_gb() or 0.0)
            except Exception:
                total_gb = 0.0

        env_mb = os.environ.get("VR_CPU_CACHE_BUDGET_MB", "").strip()
        if self._explicit_budget_bytes is not None:
            budget = self._explicit_budget_bytes
        elif env_mb:
            try:
                budget = max(64 * 1024 * 1024, int(float(env_mb) * (1024.0 ** 2)))
            except ValueError:
                budget = 4 * (1024 ** 3)
        elif total_gb > 0.0:
            budget = max(512 * 1024 * 1024, int(total_gb * (1024.0 ** 3) * self._budget_fraction))
        else:
            budget = 4 * (1024 ** 3)

        avail_b = int(float(avail_gb) * (1024.0 ** 3)) if avail_gb is not None and avail_gb >= 0 else 0
        headroom_b = int(max(self._min_headroom_gb, total_gb * 0.12) * (1024.0 ** 3)) if total_gb > 0 else 0
        return int(budget), int(avail_b), int(headroom_b)

    def register(self, cache_obj: Any) -> None:
        with self._lock:
            alive = self._prune_dead()
            if any(o is cache_obj for o in alive):
                return
            self._caches.append(weakref.ref(cache_obj))

    def _prune_dead(self) -> list[Any]:
        refs: list[weakref.ReferenceType[Any]] = []
        objs: list[Any] = []
        for r in self._caches:
            o = r()
            if o is not None:
                refs.append(r)
                objs.append(o)
        self._caches = refs
        return objs

    def reclaim_for(self, need_bytes: int = 0, *, exclude: Any | None = None) -> int:
        nb = max(0, int(need_bytes))
        reclaimed = 0
        with self._lock:
            budget, avail_b, headroom_b = self._effective_limits()
            objs = self._prune_dead()
            if not objs:
                return 0
            cur_used = sum(int(getattr(o, "total_bytes", 0) or 0) for o in objs)
            over_budget = (budget > 0) and ((cur_used + nb) > budget)
            low_ram = (
                self._explicit_budget_bytes is None
                and avail_b > 0
                and headroom_b > 0
                and (avail_b - nb) < headroom_b
            )
            if not (over_budget or low_ram):
                return 0
            need_free = 0
            if over_budget:
                need_free = max(need_free, (cur_used + nb) - budget)
            if low_ram:
                need_free = max(need_free, headroom_b - (avail_b - nb))

            self.gc_runs += 1
            while reclaimed < need_free:
                best_o = None
                best_ts = None
                for o in objs:
                    if o is exclude:
                        continue
                    ts = o._gc_oldest_ts()
                    if ts is None:
                        continue
                    if best_ts is None or ts < best_ts:
                        best_ts = ts
                        best_o = o
                if best_o is None:
                    if exclude is not None and len(exclude) > 1:
                        best_o = exclude
                    else:
                        break
                freed = int(best_o._gc_evict_one() or 0)
                self.gc_evictions += 1
                reclaimed += freed
                self.gc_reclaimed_bytes += freed
                if freed <= 0:
                    continue
        if reclaimed > 0:
            gc.collect()
            trim_host_heap()
        return reclaimed

    def collect(self, *, clear_all: bool = False) -> dict[str, int]:
        reclaimed = 0
        with self._lock:
            objs = self._prune_dead()
            if clear_all:
                for o in objs:
                    reclaimed += int(getattr(o, "total_bytes", 0) or 0)
                    o.clear(trim_heap=False)
                self.gc_runs += 1
                self.gc_reclaimed_bytes += reclaimed
            else:
                reclaimed = self.reclaim_for(0)
        gc.collect()
        trim_host_heap()
        return {"reclaimed_bytes": int(reclaimed), "cached_bytes": self.total_bytes()}

    def total_bytes(self) -> int:
        with self._lock:
            return int(sum(int(getattr(o, "total_bytes", 0) or 0) for o in self._prune_dead()))

    def stats(self) -> dict[str, int]:
        with self._lock:
            budget, avail_b, headroom_b = self._effective_limits()
            objs = self._prune_dead()
            return {
                "registered_caches": len(objs),
                "cached_bytes": sum(int(getattr(o, "total_bytes", 0) or 0) for o in objs),
                "budget_bytes": int(budget),
                "host_avail_bytes": int(avail_b),
                "min_headroom_bytes": int(headroom_b),
                "gc_runs": int(self.gc_runs),
                "gc_evictions": int(self.gc_evictions),
                "gc_reclaimed_bytes": int(self.gc_reclaimed_bytes),
            }


_PROCESS_MEMORY_GC = ProcessMemoryGC()


def get_process_memory_gc() -> ProcessMemoryGC:
    """Return the process-wide `ProcessMemoryGC` singleton coordinating all `ByteBudgetCache`s."""
    return _PROCESS_MEMORY_GC


class ByteBudgetCache(Generic[K, V]):
    """Pythonic dict-like, byte-capped RAII LRU cache backed by `ProcessMemoryGC`.

    Supports both classic `.get()`/`.put()` AND standard Python dict syntax (`cache[k] = v`,
    `v = cache[k]`, `del cache[k]`, `cache.get_many(keys)`), automatically participating in
    process-wide cross-cache GC under Host-RAM pressure and calling `trim_host_heap()` on exit.
    """

    def __init__(
        self,
        *,
        max_mb: float = 2048.0,
        max_entries: int = 128,
        size_fn: Callable[[Any], int] | None = None,
        reject_oversized: bool = True,
        trim_on_clear: bool = True,
        gc_governor: ProcessMemoryGC | None = None,
    ) -> None:
        if float(max_mb) <= 0.0:
            raise ValueError(f"ByteBudgetCache requires max_mb > 0, got {max_mb!r}")
        self.max_bytes: int = max(1, int(float(max_mb) * float(1024 ** 2)))
        self.max_entries: int = max(1, int(max_entries))
        self._size_fn = size_fn or estimate_object_nbytes
        self.reject_oversized = bool(reject_oversized)
        self.trim_on_clear = bool(trim_on_clear)
        self._gc = gc_governor if gc_governor is not None else get_process_memory_gc()

        self._store: "OrderedDict[K, V]" = OrderedDict()
        self._sizes: dict[K, int] = {}
        self._access_ts: dict[K, int] = {}
        self._total_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._rejected: int = 0
        self._gc.register(self)

    def _gc_oldest_ts(self) -> int | None:
        if not self._store:
            return None
        oldest_k = next(iter(self._store))
        return self._access_ts.get(oldest_k, 0)

    def _gc_evict_one(self) -> int:
        if not self._store:
            return 0
        ev_k, _ev_v = self._store.popitem(last=False)
        ev_sz = int(self._sizes.pop(ev_k, 0))
        self._access_ts.pop(ev_k, None)
        self._total_bytes = max(0, self._total_bytes - ev_sz)
        self._evictions += 1
        return ev_sz

    @property
    def total_bytes(self) -> int:
        return int(self._total_bytes)

    @property
    def used_mb(self) -> float:
        return round(float(self._total_bytes) / float(1024 ** 2), 3)

    @property
    def max_mb(self) -> float:
        return round(float(self.max_bytes) / float(1024 ** 2), 3)

    def get(self, key: K, default: Any = None) -> Any:
        if key in self._store:
            self._hits += 1
            self._store.move_to_end(key)
            self._access_ts[key] = time.monotonic_ns()
            return self._store[key]
        self._misses += 1
        return default

    def get_many(self, keys: Sequence[K]) -> list[V] | None:
        """Atomically fetch all `keys` (refreshing LRU) or return `None` if ANY key was evicted."""
        for k in keys:
            if k not in self._store:
                self._misses += len(keys)
                return None
        out: list[V] = []
        now_ns = time.monotonic_ns()
        for k in keys:
            self._store.move_to_end(k)
            self._access_ts[k] = now_ns
            out.append(self._store[k])
        self._hits += len(keys)
        return out

    def put(self, key: K, value: V, *, nbytes: int | None = None) -> bool:
        """Insert/update `key -> value`, evicting LRU entries to stay strictly within budget.

        Returns True if stored, False if skipped due to `reject_oversized=True`.
        """
        sz = max(0, int(nbytes)) if nbytes is not None else max(0, int(self._size_fn(value)))
        if self.reject_oversized and sz > self.max_bytes:
            self._rejected += 1
            return False

        old_sz = self._sizes.pop(key, 0)
        if key in self._store:
            self._store.pop(key, None)
            self._access_ts.pop(key, None)
            self._total_bytes = max(0, self._total_bytes - old_sz)

        # Trigger global process-wide GC across other caches before admitting large entries
        if sz > 0:
            self._gc.reclaim_for(sz, exclude=self)

        # Evict oldest local entries BEFORE inserting so peak live bytes never overshoot unnecessarily
        while self._store and (
            len(self._store) >= self.max_entries or (self._total_bytes + sz) > self.max_bytes
        ):
            self._gc_evict_one()

        self._store[key] = value
        self._sizes[key] = sz
        self._access_ts[key] = time.monotonic_ns()
        self._total_bytes += sz
        self._store.move_to_end(key)
        return True

    def pop(self, key: K, default: Any = None) -> Any:
        if key not in self._store:
            return default
        val = self._store.pop(key)
        sz = self._sizes.pop(key, 0)
        self._access_ts.pop(key, None)
        self._total_bytes = max(0, self._total_bytes - sz)
        return val

    def clear(self, *, trim_heap: bool | None = None) -> None:
        had_items = bool(self._store)
        self._store.clear()
        self._sizes.clear()
        self._access_ts.clear()
        self._total_bytes = 0
        do_trim = self.trim_on_clear if trim_heap is None else bool(trim_heap)
        if had_items and do_trim:
            gc.collect()
            trim_host_heap()

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._store),
            "max_entries": self.max_entries,
            "used_mb": self.used_mb,
            "max_mb": self.max_mb,
            "hits": int(self._hits),
            "misses": int(self._misses),
            "evictions": int(self._evictions),
            "rejected": int(self._rejected),
        }

    def __getitem__(self, key: K) -> V:
        if key not in self._store:
            self._misses += 1
            raise KeyError(key)
        self._hits += 1
        self._store.move_to_end(key)
        self._access_ts[key] = time.monotonic_ns()
        return self._store[key]

    def __setitem__(self, key: K, value: V) -> None:
        self.put(key, value)

    def __delitem__(self, key: K) -> None:
        if key not in self._store:
            raise KeyError(key)
        self.pop(key)

    def __iter__(self) -> Iterator[K]:
        return iter(self._store)

    def __contains__(self, key: object) -> bool:
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)

    def __enter__(self) -> "ByteBudgetCache[K, V]":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.clear()


def _process_rss_bytes_fast() -> int:
    """Best-effort fast (<0.05 ms) current process RSS in bytes (0 if unavailable)."""
    if os.name == "posix":
        try:
            with open("/proc/self/statm", encoding="ascii") as fh:
                parts = fh.read().split()
            if len(parts) >= 2:
                return int(parts[1]) * int(os.sysconf("SC_PAGE_SIZE"))
        except Exception:
            return 0
    if os.name == "nt":
        try:
            import ctypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return int(pmc.WorkingSetSize)
        except Exception:
            return 0
    return 0


_LAST_SCOPE_GC_TS: float = 0.0
_LAST_SCOPE_GC_RSS_B: int = 0
_DEFAULT_SCOPE_GC_COOLDOWN_S: float = 10.0
_SCOPE_GC_RSS_GROWTH_B: int = 128 * 1024 * 1024
_SCOPE_GC_FREED_BYTES_THRESH: int = 32 * 1024 * 1024


class ResourceScope:
    """Unified Pythonic RAII scope (`ExitStack`) combining hooks, patches, caches, tempdirs & GC.

    Usage:
        with resource_scope("arm_probe") as scope:
            cache = scope.cache(max_mb=1024, max_entries=64)
            scope.hooks.add(layer, my_hook)
            scope.patches.patch(obj, "fn", wrapped_fn)
            tmp = scope.tempdir()
        # Deterministic LIFO teardown; skips expensive full-heap `gc.collect()` when only
        # lightweight hooks/patches were used, and applies cooldown/RSS gating otherwise!
    """

    def __init__(
        self,
        label: str = "scope",
        *,
        trim_on_exit: bool = True,
        gc_cooldown_s: float | None = None,
    ) -> None:
        self.label = str(label)
        self.trim_on_exit = bool(trim_on_exit)
        if gc_cooldown_s is not None:
            self._gc_cooldown_s = max(0.0, float(gc_cooldown_s))
        else:
            raw_cd = os.environ.get("VR_SCOPE_GC_COOLDOWN_S", "").strip()
            try:
                self._gc_cooldown_s = max(0.0, float(raw_cd)) if raw_cd else _DEFAULT_SCOPE_GC_COOLDOWN_S
            except ValueError:
                self._gc_cooldown_s = _DEFAULT_SCOPE_GC_COOLDOWN_S
        self._stack = ExitStack()
        self.hooks = ScopedHookGroup()
        self.patches = ScopedPatchGroup()
        self._caches: list[ByteBudgetCache[Any, Any]] = []
        self._used_heavy_resources: bool = False
        self._closed: bool = False
        self._entered: bool = False
        self._stack.callback(self.hooks.remove_all)
        self._stack.callback(self.patches.restore_all)

    def cache(
        self,
        *,
        max_mb: float = 2048.0,
        max_entries: int = 128,
        size_fn: Callable[[Any], int] | None = None,
        reject_oversized: bool = True,
    ) -> ByteBudgetCache[Any, Any]:
        """Create a GC-governed `ByteBudgetCache` bound to this scope's lifetime."""
        self._used_heavy_resources = True
        c: ByteBudgetCache[Any, Any] = ByteBudgetCache(
            max_mb=max_mb,
            max_entries=max_entries,
            size_fn=size_fn,
            reject_oversized=reject_oversized,
            trim_on_clear=False,
        )
        self._caches.append(c)
        self._stack.callback(c.clear, trim_heap=False)
        return c

    def tempdir(self, prefix: str = "vr_scope_") -> str:
        """Create a private scratch directory automatically deleted when this scope exits."""
        self._used_heavy_resources = True
        d = tempfile.mkdtemp(prefix=prefix)
        self._stack.callback(shutil.rmtree, d, True)
        return d

    def enter_context(self, cm: Any) -> Any:
        """Enter any context manager (e.g. an inference engine or file) and auto-exit on scope close."""
        self._used_heavy_resources = True
        return self._stack.enter_context(cm)

    def callback(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Register an arbitrary LIFO cleanup callback."""
        self._used_heavy_resources = True
        self._stack.callback(fn, *args, **kwargs)

    def close(self, *, force_gc: bool = False) -> None:
        global _LAST_SCOPE_GC_TS, _LAST_SCOPE_GC_RSS_B
        if self._closed:
            return
        self._closed = True
        freed_cache_bytes = 0
        for c in self._caches:
            try:
                freed_cache_bytes += int(getattr(c, "total_bytes", getattr(c, "nbytes", 0)) or 0)
            except Exception:
                pass
        try:
            self._stack.close()
        finally:
            self._caches.clear()
            if self.trim_on_exit:
                should_gc = bool(force_gc)
                if not should_gc and (self._used_heavy_resources or freed_cache_bytes > 0):
                    if freed_cache_bytes >= _SCOPE_GC_FREED_BYTES_THRESH or self._gc_cooldown_s <= 0.0:
                        should_gc = True
                    else:
                        now_m = time.monotonic()
                        if _LAST_SCOPE_GC_TS <= 0.0 or (now_m - _LAST_SCOPE_GC_TS) >= self._gc_cooldown_s:
                            should_gc = True
                        else:
                            cur_rss = _process_rss_bytes_fast()
                            if cur_rss > 0 and _LAST_SCOPE_GC_RSS_B > 0 and (cur_rss - _LAST_SCOPE_GC_RSS_B) >= _SCOPE_GC_RSS_GROWTH_B:
                                should_gc = True
                if should_gc:
                    gc.collect()
                    trim_host_heap()
                    _LAST_SCOPE_GC_TS = time.monotonic()
                    rss_after = _process_rss_bytes_fast()
                    if rss_after > 0:
                        _LAST_SCOPE_GC_RSS_B = rss_after

    def __enter__(self) -> "ResourceScope":
        self._entered = True
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        if not self._closed and (
            len(getattr(self, "hooks", ())) > 0
            or len(getattr(self, "patches", ())) > 0
            or bool(getattr(self, "_caches", ()))
        ):
            _emit_leak_warning(
                f"ResourceScope({self.label!r}) garbage-collected without exiting `with` / calling `.close()`!"
            )
            try:
                self.close()
            except Exception:
                pass


def resource_scope(
    label: str = "scope",
    *,
    trim_on_exit: bool = True,
    gc_cooldown_s: float | None = None,
) -> ResourceScope:
    """Create a unified Pythonic `ResourceScope` context manager."""
    return ResourceScope(label=label, trim_on_exit=trim_on_exit, gc_cooldown_s=gc_cooldown_s)


__all__ = [
    "ByteBudgetCache",
    "ProcessMemoryGC",
    "ResourceScope",
    "ScopedHookGroup",
    "ScopedPatchGroup",
    "estimate_object_nbytes",
    "get_process_memory_gc",
    "resource_scope",
    "scoped_hooks",
    "scoped_patch",
]
