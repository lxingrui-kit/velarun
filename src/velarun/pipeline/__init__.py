"""Pipeline DAG orchestration, resumable logs, partial eval checkpoints, and declarative metric gates."""

from velarun.pipeline.checkpoint import (
    PARTIAL_EXT,
    append_partial_records,
    cleanup_partial,
    iter_partial_search_dirs,
    load_partial_records,
    partial_path_for,
)
from velarun.pipeline.engine import Pipeline, PipelineContext, PipelineError, StageResult
from velarun.pipeline.gates import Gate, Versus, clause_holds, evaluate_gates, parse_clause
from velarun.pipeline.resumable import ResumableLog
from velarun.pipeline.stage import Stage

__all__ = [
    "Gate",
    "PARTIAL_EXT",
    "Pipeline",
    "PipelineContext",
    "PipelineError",
    "ResumableLog",
    "Stage",
    "StageResult",
    "Versus",
    "append_partial_records",
    "clause_holds",
    "cleanup_partial",
    "evaluate_gates",
    "iter_partial_search_dirs",
    "load_partial_records",
    "parse_clause",
    "partial_path_for",
]
