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
