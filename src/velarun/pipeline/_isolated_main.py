"""Clean `python -m velarun.pipeline._isolated_main` CLI wrapper avoiding runpy double-import warnings."""
from __future__ import annotations

from velarun.pipeline.isolated_runner import _main

if __name__ == "__main__":
    raise SystemExit(_main())
