"""Entrypoint for `python -m velarun.lint` (zero RuntimeWarning package invocation)."""
from __future__ import annotations

from velarun.lint.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
