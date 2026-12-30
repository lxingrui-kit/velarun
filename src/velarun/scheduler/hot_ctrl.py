"""Thin re-export of `velarun.scheduler.batch_control` for external callers."""
from __future__ import annotations

from velarun.scheduler.batch_control import (
    BatchPolicyState,
    EvalBatchController,
    HotEvalState,
    _candidate_batch_sizes,
    _choose_next_bs,
    _predict_vram_gb,
    _throughput_saturated,
    fit_empirical_vram_slope,
    manage_dyn_eval_bs,
    predict_vram_gb,
    stabilization_window_s,
)

__all__ = [
    "BatchPolicyState",
    "EvalBatchController",
    "HotEvalState",
    "_candidate_batch_sizes",
    "_choose_next_bs",
    "_predict_vram_gb",
    "_throughput_saturated",
    "fit_empirical_vram_slope",
    "manage_dyn_eval_bs",
    "predict_vram_gb",
    "stabilization_window_s",
]
