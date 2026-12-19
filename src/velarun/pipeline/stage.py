"""Declarative pipeline stage definition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Stage:
    """Single execution unit in a `Pipeline` DAG.

    Attributes:
        name: Unique stage identifier (used in CLI `--only` / `--from` and stamps).
        fn: Callable `(PipelineContext) -> Any` performing the stage work.
        deps: Upstream stage names that must complete before this stage runs.
        verify: Optional callable `(PipelineContext) -> bool` checking outputs exist/valid.
        retry: Number of automatic retries after an exception or failed `verify`.
        cache_key: Optional callable `(PipelineContext) -> str` returning a digest/key.
            When unchanged from `.stage_stamps.json` (and `verify` passes if set),
            the stage is skipped as a cache hit unless `force=True`.
        stamp_file: Optional path (relative to workdir or absolute) written/checked as stamp.
        required: If False, failure logs a warning and allows unrelated stages to proceed.
        notify_label: Human-readable label for Feishu stage notifications (defaults to `name`).
    """

    name: str
    fn: Callable[[Any], Any]
    deps: tuple[str, ...] = ()
    verify: Callable[[Any], bool] | None = None
    retry: int = 0
    cache_key: Callable[[Any], str] | None = None
    stamp_file: str | None = None
    required: bool = True
    notify_label: str | None = None
    prefetch: Any | None = None
