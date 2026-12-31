"""Subprocess CLI entry point for `velarun.scheduler.resident_bridge` (avoids `runpy` double-import warning)."""
from __future__ import annotations

from velarun.scheduler.resident_bridge import main

if __name__ == "__main__":
    raise SystemExit(main())
