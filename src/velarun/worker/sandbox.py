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
from contextlib import contextmanager
import gc
from typing import Any, Callable, Generic, Iterator, Literal, TypeVar

from velarun.worker.torch_guard import trim_host_heap

K = TypeVar("K")
V = TypeVar("V")

_MISSING = object()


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


class ByteBudgetCache(Generic[K, V]):
    """Hard byte-capped + entry-capped RAII LRU cache preventing unbounded Host-RAM blowup.

    Designed as a drop-in replacement for hand-rolled `dict`/`OrderedDict` CPU tensor caches:
      - Enforces BOTH `max_bytes` (`max_mb`) AND `max_entries` on every `put()`.
      - Oversized single items exceeding `max_bytes` (when `reject_oversized=True`) are skipped
        cleanly instead of blowing past the memory budget.
      - Exiting `with ByteBudgetCache(...) as cache:` clears all entries, runs `gc.collect()`,
        and calls `trim_host_heap()` (`malloc_trim(0)` on Linux) to return freed arenas to the OS.
    """

    def __init__(
        self,
        *,
        max_mb: float = 2048.0,
        max_entries: int = 128,
        size_fn: Callable[[Any], int] | None = None,
        reject_oversized: bool = True,
        trim_on_clear: bool = True,
    ) -> None:
        if float(max_mb) <= 0.0:
            raise ValueError(f"ByteBudgetCache requires max_mb > 0, got {max_mb!r}")
        self.max_bytes: int = max(1, int(float(max_mb) * float(1024 ** 2)))
        self.max_entries: int = max(1, int(max_entries))
        self._size_fn = size_fn or estimate_object_nbytes
        self.reject_oversized = bool(reject_oversized)
        self.trim_on_clear = bool(trim_on_clear)

        self._store: "OrderedDict[K, V]" = OrderedDict()
        self._sizes: dict[K, int] = {}
        self._total_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._rejected: int = 0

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
            return self._store[key]
        self._misses += 1
        return default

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
            self._total_bytes = max(0, self._total_bytes - old_sz)

        # Evict oldest entries BEFORE inserting so peak live bytes never overshoot unnecessarily
        while self._store and (
            len(self._store) >= self.max_entries or (self._total_bytes + sz) > self.max_bytes
        ):
            ev_k, _ev_v = self._store.popitem(last=False)
            ev_sz = self._sizes.pop(ev_k, 0)
            self._total_bytes = max(0, self._total_bytes - ev_sz)
            self._evictions += 1

        self._store[key] = value
        self._sizes[key] = sz
        self._total_bytes += sz
        self._store.move_to_end(key)
        return True

    def pop(self, key: K, default: Any = None) -> Any:
        if key not in self._store:
            return default
        val = self._store.pop(key)
        sz = self._sizes.pop(key, 0)
        self._total_bytes = max(0, self._total_bytes - sz)
        return val

    def clear(self, *, trim_heap: bool | None = None) -> None:
        had_items = bool(self._store)
        self._store.clear()
        self._sizes.clear()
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

    def __contains__(self, key: object) -> bool:
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)

    def __enter__(self) -> "ByteBudgetCache[K, V]":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.clear()


__all__ = [
    "ByteBudgetCache",
    "ScopedHookGroup",
    "ScopedPatchGroup",
    "estimate_object_nbytes",
    "scoped_hooks",
    "scoped_patch",
]
