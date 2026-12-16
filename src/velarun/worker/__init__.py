"""Worker-side runtime helpers: dynamic batch client, atomic IO, heartbeats, stats, and FlashAttention guards."""
from __future__ import annotations

from velarun.worker.batch_client import (
    EVAL_BS_ACK_ENV,
    EVAL_BS_CTRL_ENV,
    EvalBatchClient,
    EvalBatchWorker,
    OomBackoffConfig,
    is_cuda_oom,
)
from velarun.worker.io import atomic_write_json, atomic_write_text, replace_with_retry
from velarun.worker.runtime import (
    DEADLINE_EXIT_CODE,
    check_session_deadline,
    emit_eval_heartbeat,
    publish_artifact,
)
from velarun.worker.stats import exact_mcnemar_two_sided, paired_record_stats, wilson_ci
from velarun.worker.torch_guard import (
    FLASH_ATTN_EXIT_CODE,
    FlashAttentionEvictedError,
    clear_cuda,
    collect_eos_ids,
    flash_attn_guard,
    left_pad_encode,
    left_pad_token_ids,
    load_frozen_base_model,
    load_with_native_preferred,
    model_sdpa_head_dims,
    parse_batch_size_arg,
    peak_gb,
    preimport_dynamo_and_generation,
    probe_cuda_flash_attn,
    resolve_auto_batch_size,
    strip_think_block,
    sync_ms,
)

__all__ = [
    "DEADLINE_EXIT_CODE",
    "EVAL_BS_ACK_ENV",
    "EVAL_BS_CTRL_ENV",
    "FLASH_ATTN_EXIT_CODE",
    "EvalBatchClient",
    "EvalBatchWorker",
    "FlashAttentionEvictedError",
    "OomBackoffConfig",
    "atomic_write_json",
    "atomic_write_text",
    "check_session_deadline",
    "clear_cuda",
    "collect_eos_ids",
    "emit_eval_heartbeat",
    "exact_mcnemar_two_sided",
    "flash_attn_guard",
    "is_cuda_oom",
    "left_pad_encode",
    "left_pad_token_ids",
    "load_frozen_base_model",
    "load_with_native_preferred",
    "model_sdpa_head_dims",
    "paired_record_stats",
    "parse_batch_size_arg",
    "peak_gb",
    "preimport_dynamo_and_generation",
    "probe_cuda_flash_attn",
    "publish_artifact",
    "replace_with_retry",
    "resolve_auto_batch_size",
    "strip_think_block",
    "sync_ms",
    "wilson_ci",
]
