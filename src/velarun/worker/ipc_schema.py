"""Typed IPC schema (v2) shared by `EvalBatchController` and `EvalBatchClient`.

Preserves 100% backward compatibility with legacy JSON field aliases
(`target_bs`/`batch_size`, `active_bs`/`batch_size`, `oom_bs`/`oom_ceiling`,
`ack_seq`/`seq`) while standardizing schema v2 telemetry fields
(`allow_downshift`, `tokens_per_sec`, `torch_reserved_gb`, `torch_allocated_gb`,
`dxgi_nonlocal_gb`).
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

IPC_SCHEMA_VERSION = 2


class EvalCtrlMsg(TypedDict, total=False):
    schema_ver: int
    job: str
    seq: int
    target_bs: int
    batch_size: int
    allow_reprobe: bool
    allow_downshift: bool
    reason: str
    scheduler_pid: int
    token: str
    ts: float


class EvalAckMsg(TypedDict, total=False):
    schema_ver: int
    client_id: str
    batch_size: int
    active_bs: int
    initial_batch_size: int
    max_batch_size: int
    oom_ceiling: int | None
    oom_bs: int | None
    oom_count: int
    oom_phase: str
    seq: int
    ack_seq: int
    step: int
    phase: str
    live_bs: int
    live_bs_reported: bool
    remaining_items: int
    active_tokens: int
    token_budget_pauses: int
    watermark_pauses: int
    tokens_per_sec: float
    gen_tokens: int
    decode_steps: int
    sub_done: int
    sub_total: int
    sub_open: bool
    sub_unit: str
    torch_reserved_gb: float
    torch_allocated_gb: float
    dxgi_nonlocal_gb: float
    fixed_pool: bool
    ts: float


def _as_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _as_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def build_ctrl_msg(
    *,
    job: str,
    seq: int,
    target_bs: int,
    reason: str = "",
    allow_reprobe: bool = False,
    allow_downshift: bool = True,
    scheduler_pid: int = 0,
    token: str = "",
    ts: float | None = None,
) -> EvalCtrlMsg:
    """Build a schema-v2 scheduler control message carrying both canonical and legacy keys."""
    bs = int(target_bs)
    return {
        "schema_ver": IPC_SCHEMA_VERSION,
        "job": str(job),
        "seq": int(seq),
        "target_bs": bs,
        "batch_size": bs,
        "allow_reprobe": bool(allow_reprobe),
        "allow_downshift": bool(allow_downshift),
        "reason": str(reason or ""),
        "scheduler_pid": int(scheduler_pid),
        "token": str(token or ""),
        "ts": time.time() if ts is None else float(ts),
    }


def parse_ctrl_msg(doc: Any) -> EvalCtrlMsg | None:
    """Parse and normalize a scheduler control dict (v1 legacy or v2)."""
    if not isinstance(doc, dict):
        return None
    if "batch_size" not in doc and "target_bs" not in doc:
        return None
    raw_bs = doc.get("batch_size") if doc.get("batch_size") is not None else doc.get("target_bs")
    bs = _as_int(raw_bs, 0)
    out: EvalCtrlMsg = {
        "schema_ver": _as_int(doc.get("schema_ver"), 1),
        "job": str(doc.get("job") or ""),
        "target_bs": bs,
        "batch_size": bs,
        "allow_reprobe": bool(doc.get("allow_reprobe", False)),
        "allow_downshift": bool(doc.get("allow_downshift", True)),
        "reason": str(doc.get("reason") or ""),
        "scheduler_pid": _as_int(doc.get("scheduler_pid"), 0),
        "token": str(doc.get("token") or ""),
        "ts": _as_float(doc.get("ts"), 0.0),
    }
    if doc.get("seq") is not None:
        out["seq"] = _as_int(doc.get("seq"), 0)
    return out


def build_ack_msg(
    *,
    client_id: str,
    active_bs: int,
    initial_batch_size: int,
    max_batch_size: int,
    oom_bs: int | None,
    oom_count: int,
    oom_phase: str,
    ack_seq: int,
    step: int,
    phase: str = "",
    live_bs: int = 0,
    live_bs_reported: bool = False,
    remaining_items: int = 0,
    active_tokens: int = 0,
    token_budget_pauses: int = 0,
    watermark_pauses: int = 0,
    tokens_per_sec: float = 0.0,
    gen_tokens: int = 0,
    decode_steps: int = 0,
    sub_done: int = 0,
    sub_total: int = 0,
    sub_open: bool = False,
    sub_unit: str = "",
    torch_reserved_gb: float = 0.0,
    torch_allocated_gb: float = 0.0,
    dxgi_nonlocal_gb: float = 0.0,
    fixed_pool: bool = False,
    ts: float | None = None,
) -> EvalAckMsg:
    """Build a schema-v2 worker ack message carrying both canonical and legacy keys."""
    bs = int(active_bs)
    seq_i = int(ack_seq)
    oom_val = int(oom_bs) if oom_bs is not None else None
    return {
        "schema_ver": IPC_SCHEMA_VERSION,
        "client_id": str(client_id or ""),
        "batch_size": bs,
        "active_bs": bs,
        "initial_batch_size": int(initial_batch_size),
        "max_batch_size": int(max_batch_size),
        "oom_ceiling": oom_val,
        "oom_bs": oom_val,
        "oom_count": int(oom_count),
        "oom_phase": str(oom_phase or ""),
        "seq": seq_i,
        "ack_seq": seq_i,
        "step": int(step),
        "phase": str(phase or ""),
        "live_bs": int(live_bs),
        "live_bs_reported": bool(live_bs_reported),
        "remaining_items": int(remaining_items),
        "active_tokens": int(active_tokens),
        "token_budget_pauses": int(token_budget_pauses),
        "watermark_pauses": int(watermark_pauses),
        "tokens_per_sec": round(max(0.0, float(tokens_per_sec or 0.0)), 3),
        "gen_tokens": max(0, int(gen_tokens or 0)),
        "decode_steps": max(0, int(decode_steps or 0)),
        "sub_done": max(0, int(sub_done or 0)),
        "sub_total": max(0, int(sub_total or 0)),
        "sub_open": bool(sub_open),
        "sub_unit": str(sub_unit or ""),
        "torch_reserved_gb": round(max(0.0, float(torch_reserved_gb or 0.0)), 3),
        "torch_allocated_gb": round(max(0.0, float(torch_allocated_gb or 0.0)), 3),
        "dxgi_nonlocal_gb": round(max(0.0, float(dxgi_nonlocal_gb or 0.0)), 4),
        "fixed_pool": bool(fixed_pool),
        "ts": round(time.time() if ts is None else float(ts), 2),
    }


def parse_ack_msg(doc: Any) -> EvalAckMsg | None:
    """Parse and normalize a worker ack dict (v1 legacy or v2)."""
    if not isinstance(doc, dict):
        return None
    active = _as_int(doc.get("active_bs") if doc.get("active_bs") is not None else doc.get("batch_size"), 0)
    raw_oom = doc.get("oom_bs") if doc.get("oom_bs") is not None else doc.get("oom_ceiling")
    oom_val = _as_int(raw_oom, 0) if raw_oom is not None else None
    if oom_val is not None and oom_val <= 0:
        oom_val = None
    seq_val = _as_int(doc.get("ack_seq") if doc.get("ack_seq") is not None else doc.get("seq"), 0)
    return {
        "schema_ver": _as_int(doc.get("schema_ver"), 1),
        "client_id": str(doc.get("client_id") or ""),
        "batch_size": active,
        "active_bs": active,
        "initial_batch_size": _as_int(doc.get("initial_batch_size"), 0),
        "max_batch_size": _as_int(doc.get("max_batch_size"), 0),
        "oom_ceiling": oom_val,
        "oom_bs": oom_val,
        "oom_count": _as_int(doc.get("oom_count"), 0),
        "oom_phase": str(doc.get("oom_phase") or ""),
        "seq": seq_val,
        "ack_seq": seq_val,
        "step": _as_int(doc.get("step"), 0),
        "phase": str(doc.get("phase") or ""),
        "live_bs": _as_int(doc.get("live_bs"), 0),
        "live_bs_reported": bool(doc.get("live_bs_reported", False)),
        "remaining_items": _as_int(doc.get("remaining_items"), 0),
        "active_tokens": _as_int(doc.get("active_tokens"), 0),
        "token_budget_pauses": _as_int(doc.get("token_budget_pauses"), 0),
        "watermark_pauses": _as_int(doc.get("watermark_pauses"), 0),
        "tokens_per_sec": max(0.0, _as_float(doc.get("tokens_per_sec"), 0.0)),
        "gen_tokens": max(0, _as_int(doc.get("gen_tokens"), 0)),
        "decode_steps": max(0, _as_int(doc.get("decode_steps"), 0)),
        "sub_done": max(0, _as_int(doc.get("sub_done"), 0)),
        "sub_total": max(0, _as_int(doc.get("sub_total"), 0)),
        "sub_open": bool(doc.get("sub_open", False)),
        "sub_unit": str(doc.get("sub_unit") or ""),
        "torch_reserved_gb": max(0.0, _as_float(doc.get("torch_reserved_gb"), 0.0)),
        "torch_allocated_gb": max(0.0, _as_float(doc.get("torch_allocated_gb"), 0.0)),
        "dxgi_nonlocal_gb": max(0.0, _as_float(doc.get("dxgi_nonlocal_gb"), 0.0)),
        "fixed_pool": bool(doc.get("fixed_pool", False)),
        "ts": _as_float(doc.get("ts"), 0.0),
    }


__all__ = [
    "IPC_SCHEMA_VERSION",
    "EvalAckMsg",
    "EvalCtrlMsg",
    "build_ack_msg",
    "build_ctrl_msg",
    "parse_ack_msg",
    "parse_ctrl_msg",
]
