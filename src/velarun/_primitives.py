"""Shared low-level primitives for `velarun` (Single Source of Truth for env/JSON/atomic I/O).

Eliminates duplicated `_env_any`, `_env_float`, `_atomic_write_json`, `_atomic_write_text`,
and `_read_json_safe` implementations across `models/download.py`, `profiler/autoprof.py`,
`worker/batch_client.py`, and `scheduler/`.
"""
from __future__ import annotations

import json
import os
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


def atomic_write_text(path: str, text: str) -> None:
    """Crash-safe atomic UTF-8 text write (`tmp + os.replace`)."""
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def atomic_write_json(path: str, payload: Any, *, indent: int = 2) -> None:
    """Crash-safe atomic UTF-8 JSON write (`tmp + os.replace`)."""
    data = json.dumps(payload, ensure_ascii=False, indent=indent) + "\n"
    atomic_write_text(path, data)


def read_json_safe(path: str) -> dict[str, Any] | None:
    """Best-effort JSON dict reader returning `None` on missing/corrupt/non-dict files."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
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

