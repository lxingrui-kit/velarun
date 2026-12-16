"""Atomic file I/O helpers with Windows Defender/indexer retry backoff."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any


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


def atomic_write_json(path: Path | str, obj: Any, *, indent: int = 2, sort_keys: bool = False) -> None:
    """Write JSON atomically via a PID-scoped temporary file in the same directory."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent, sort_keys=sort_keys) + "\n", encoding="utf-8")
    replace_with_retry(tmp, p)


def atomic_write_text(path: Path | str, text: str) -> None:
    """Write UTF-8 LF-normalized text atomically via a PID-scoped temporary file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    replace_with_retry(tmp, p)
