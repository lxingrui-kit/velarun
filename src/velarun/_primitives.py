"""Shared low-level primitives for `velarun` (Single Source of Truth for env/JSON/atomic I/O).

Eliminates duplicated `_env_any`, `_env_float`, `atomic_write_json`, `atomic_write_text`,
`replace_with_retry`, and `read_json_safe` implementations across the codebase.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Sequence


def env_any(*keys: str, default: str = "") -> str:
    """Return the first non-empty stripped environment variable among `keys`, else `default`."""
    for k in keys:
        val = os.environ.get(k, "").strip()
        if val != "":
            return val
    return default


def env_float(keys: Sequence[str], default: float) -> float:
    """Parse the first non-empty environment variable among `keys` as `float`, else `default`."""
    raw = env_any(*keys)
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def replace_with_retry(src: Path | str, dst: Path | str, *, attempts: int = 6) -> None:
    """Atomically replace `dst` with `src`, retrying transient Windows PermissionError locks."""
    n = max(1, int(attempts))
    for attempt in range(n):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt >= n - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def atomic_write_text(path: Path | str, text: str) -> None:
    """Crash-safe, thread-safe, Windows-retry-safe atomic UTF-8 text write (`tmp + os.replace`)."""
    p_str = os.fspath(path)
    d = os.path.dirname(os.path.abspath(p_str))
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = f"{p_str}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        replace_with_retry(tmp, p_str)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(
    path: Path | str,
    payload: Any,
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> None:
    """Crash-safe, thread-safe, Windows-retry-safe atomic UTF-8 JSON write (`tmp + os.replace`)."""
    data = json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=sort_keys) + "\n"
    atomic_write_text(path, data)


def read_json_safe(path: Path | str) -> dict[str, Any] | None:
    """Best-effort JSON dict reader returning `None` on missing/corrupt/non-dict files."""
    if not path:
        return None
    p_str = os.fspath(path)
    if not os.path.isfile(p_str):
        return None
    try:
        with open(p_str, encoding="utf-8") as fh:
            doc = json.load(fh)
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError):
        return None


def strict_get(
    mapping: Any,
    key: str,
    *,
    allowed_keys: Sequence[str] | frozenset[str] | set[str] | None = None,
    context: str = "",
) -> Any:
    """Fail-loud key lookup preventing silent `.get('typo_key', False)` drift across grader/probe boundaries.

    Raises `KeyError` immediately if `key` is missing OR not in `allowed_keys`, so misspelled
    result keys fail on item #1 locally instead of producing silent 0.00% runs in the cloud.
    """
    if allowed_keys is not None and key not in allowed_keys:
        ctx_s = f"[{context}] " if context else ""
        raise KeyError(
            f"{ctx_s}Key {key!r} is not in allowed schema {sorted(str(k) for k in allowed_keys)}"
        )
    if key not in mapping:
        ctx_s = f"[{context}] " if context else ""
        avail = sorted(str(k) for k in mapping.keys()) if hasattr(mapping, "keys") else []
        raise KeyError(f"{ctx_s}Missing required key {key!r} (available={avail})")
    return mapping[key]


__all__ = [
    "atomic_write_json",
    "atomic_write_text",
    "env_any",
    "env_float",
    "read_json_safe",
    "replace_with_retry",
    "strict_get",
]
