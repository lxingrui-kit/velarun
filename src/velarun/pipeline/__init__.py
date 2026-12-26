"""Pipeline DAG orchestration, RAII async asset prefetch, resumable evals, and declarative gates."""

from velarun.pipeline.checkpoint import (
    PARTIAL_EXT,
    PartialAppendSession,
    append_partial_records,
    cleanup_partial,
    iter_partial_search_dirs,
    load_partial_records,
    partial_path_for,
)
from velarun.pipeline.engine import Pipeline, PipelineContext, PipelineError, StageResult
from velarun.pipeline.eval_runner import (
    PartialHeartbeatThread,
    run_celeris_resumable_eval,
    run_resumable_eval,
)
from velarun.pipeline.gates import Gate, Versus, clause_holds, evaluate_gates, parse_clause
from velarun.pipeline.isolated_runner import (
    IsolatedChainSummary,
    IsolatedGroupResult,
    IsolatedModelGroupRunner,
    IsolatedTaskSpec,
)
from velarun.pipeline.isolation import (
    TaintedWorkerExit,
    TaskAuditReport,
    TaskIsolationPolicy,
    TaskSandbox,
    reset_managed_engine,
)
from velarun.pipeline.prefetch import (
    AssetHandle,
    AssetSpec,
    AsyncAssetPool,
    AsyncStagePrefetcher,
    PrefetchResult,
    StagePrefetchSpec,
    prewarm_safetensors_pagecache,
)
from velarun.pipeline.resident import (
    ResidentChainRunner,
    ResidentChainSummary,
    ResidentModelContext,
    ResidentTaskSpec,
    notify_resident_compute_active,
)
from velarun.pipeline.resumable import ResumableLog
from velarun.pipeline.stage import Stage

__all__ = [
    "AssetHandle",
    "AssetSpec",
    "AsyncAssetPool",
    "AsyncStagePrefetcher",
    "Gate",
    "IsolatedChainSummary",
    "IsolatedGroupResult",
    "IsolatedModelGroupRunner",
    "IsolatedTaskSpec",
    "PARTIAL_EXT",
    "PartialAppendSession",
    "PartialHeartbeatThread",
    "Pipeline",
    "PipelineContext",
    "PipelineError",
    "PrefetchResult",
    "ResidentChainRunner",
    "ResidentChainSummary",
    "ResidentModelContext",
    "ResidentTaskSpec",
    "ResumableLog",
    "Stage",
    "StagePrefetchSpec",
    "StageResult",
    "TaintedWorkerExit",
    "TaskAuditReport",
    "TaskIsolationPolicy",
    "TaskSandbox",
    "Versus",
    "append_partial_records",
    "clause_holds",
    "cleanup_partial",
    "evaluate_gates",
    "iter_partial_search_dirs",
    "load_partial_records",
    "notify_resident_compute_active",
    "parse_clause",
    "partial_path_for",
    "prewarm_safetensors_pagecache",
    "reset_managed_engine",
    "run_celeris_resumable_eval",
    "run_resumable_eval",
]
