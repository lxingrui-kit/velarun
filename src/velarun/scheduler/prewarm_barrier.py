"""Cross-model tail-overlap zero-VRAM pre-warm barrier for `velarun.scheduler`.

When the active GPU workload on a card enters its tail drain (`remaining_items <= cur_bs` or
estimated remaining wall time <= `prewarm_lead_s`), `Scheduler` can launch the next queued model
job early in **CPU/IO-only prewarm mode**:
  1. Child starts Python, imports `torch`/`transformers`/`fla`/`triton`, imports task modules,
     prefetches HF weights to disk + OS Page Cache, and prepares CPU datasets/tokenization — **0 GPU VRAM**.
  2. Child writes `VR_PREWARM_READY_PATH` and blocks cleanly in `await_gpu_turn()` polling
     `VR_PREWARM_GATE_PATH` (zero CPU, zero CUDA context creation).
  3. The exact instant the finishing GPU job exits and frees 100% of VRAM, `Scheduler` promotes
     the prewarmed process into `inflight` and signals `"go"` -> child loads weights onto an
     **empty 100%-VRAM GPU** and builds a full-card KV pool (eliminating BOTH the 30-90s cold
     switch gap AND the half-card KV pool trap!).
"""
from __future__ import annotations

import json
import os
import re
import secrets
import time
from typing import Any, Literal, Mapping, Sequence

from velarun._primitives import atomic_write_json
from velarun.scheduler.manifest import Job
from velarun.sys.proc import pid_is_alive

PREWARM_GATE_ENV = "VR_PREWARM_GATE_PATH"
PREWARM_READY_ENV = "VR_PREWARM_READY_PATH"
PREWARM_ABORT_EXIT_CODE = 84


def is_job_prewarm_capable(job: Job) -> bool:
    """Return True ONLY for jobs guaranteed not to touch CUDA before `await_gpu_turn()`."""
    if job.cpu:
        return False
    if str(job.attrs.get("resident_bridge", "")) == "1":
        return True
    return str(job.attrs.get("prewarm_capable", "")).strip().lower() in ("1", "true", "yes", "on")


def is_card_in_tail(
    card_monitor_recs: Sequence[Mapping[str, Any]],
    *,
    tail_lead_s: float = 60.0,
    now_mono: float | None = None,
) -> bool:
    """Return True when every active job on a GPU card is in its tail drain window.

    Triggers when a job is active (past `[INIT]`) AND either:
      - `remaining_items <= max(1, cur_bs, live_bs)` (exact batch tail), OR
      - `done/total` remaining items `<= max(1, cur_bs, live_bs)`, OR
      - steady-rate linear ETA `<= tail_lead_s` (when `done > 0` and `elapsed >= 5s`).
    """
    if not card_monitor_recs:
        return False
    now_m = time.monotonic() if now_mono is None else float(now_mono)
    lead = max(0.0, float(tail_lead_s))

    for rec in card_monitor_recs:
        cur_bs = int(rec.get("cur_bs") or 0)
        live_bs = int(rec.get("live_bs") or 0)
        eff_bs = max(1, cur_bs, live_bs)
        rem_items = int(rec.get("remaining_items") or 0)
        done = rec.get("done")
        total = rec.get("total")
        c_idx = int(rec.get("chain_idx") or 0)
        c_tot = int(rec.get("chain_total") or 0)

        # If a multi-task resident chain still has subsequent tasks queued after the current one, not in tail!
        if c_tot > 1 and c_idx > 0 and c_idx < c_tot:
            return False

        in_tail = False
        # 1) Direct remaining_items <= eff_bs (reported by EvalBatchClient / Celeris)
        if rem_items > 0 and cur_bs > 0 and rem_items <= eff_bs:
            in_tail = True
        # 2) Direct progress counter `(total - done) <= eff_bs` or linear ETA <= tail_lead_s
        elif isinstance(done, int) and isinstance(total, int) and total > 0 and done > 0:
            rem_n = max(0, total - done)
            if cur_bs > 0 and rem_n <= eff_bs:
                in_tail = True
            elif lead > 0.0:
                started = rec.get("phase_started") or rec.get("started")
                if isinstance(started, (int, float)) and started > 0:
                    elapsed = max(0.0, now_m - float(started))
                    if elapsed >= 5.0 and rem_n > 0:
                        eta_s = (float(rem_n) * elapsed) / float(done)
                        if eta_s <= lead:
                            in_tail = True
        if not in_tail:
            return False
    return True


def create_prewarm_gate(log_dir: str, job_name: str) -> tuple[str, str]:
    """Create initial `'wait'` gate file and return `(gate_path, ready_path)`."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(job_name or "job"))[:48]
    nonce = secrets.token_hex(4)
    gate_path = os.path.join(log_dir, f".vr_prewarm_gate_{safe}_{nonce}.json")
    ready_path = os.path.join(log_dir, f".vr_prewarm_ready_{safe}_{nonce}.json")
    atomic_write_json(gate_path, {"state": "wait", "job": job_name, "ts": time.time()})
    return gate_path, ready_path


def signal_prewarm_gate(gate_path: str, state: Literal["go", "abort"]) -> None:
    """Atomically release (`'go'`) or cancel (`'abort'`) a prewarming worker."""
    if not gate_path:
        return
    try:
        atomic_write_json(gate_path, {"state": str(state), "ts": time.time()})
    except OSError:
        pass


def read_prewarm_ready(ready_path: str) -> dict[str, Any] | None:
    """Return child readiness metadata if the prewarmed worker has finished CPU/IO prep."""
    if not ready_path or not os.path.isfile(ready_path):
        return None
    try:
        with open(ready_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError):
        return None


def cleanup_prewarm_files(gate_path: str | None, ready_path: str | None) -> None:
    for p in (gate_path, ready_path):
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def await_gpu_turn(
    *,
    label: str = "",
    poll_s: float = 0.05,
    timeout_s: float = 7200.0,
) -> bool:
    """Worker-side zero-VRAM barrier: mark CPU/IO prewarm ready and wait for Scheduler `'go'`.

    Returns:
      - `True` immediately if not launched in prewarm mode (`VR_PREWARM_GATE_PATH` unset), OR once
        Scheduler signals `'go'` (GPU is now 100% free for model load & full-card KV pool!).
      - `False` if Scheduler signals `'abort'`, times out, or parent Scheduler PID exits unexpectedly.
    """
    gate_path = os.environ.get(PREWARM_GATE_ENV, "").strip()
    if not gate_path:
        return True
    ready_path = os.environ.get(PREWARM_READY_ENV, "").strip()
    sched_pid_raw = os.environ.get("VR_SCHED_PID", "").strip()
    sched_pid = int(sched_pid_raw) if sched_pid_raw.isdigit() else 0

    t0 = time.monotonic()
    if ready_path:
        try:
            atomic_write_json(
                ready_path,
                {"ready": True, "pid": os.getpid(), "label": str(label), "ts": time.time()},
            )
        except OSError:
            pass

    sleep_dt = max(0.01, float(poll_s))
    deadline = t0 + max(1.0, float(timeout_s))
    while True:
        try:
            with open(gate_path, encoding="utf-8") as fh:
                doc = json.load(fh)
            st = str(doc.get("state") or "wait").strip().lower()
            if st == "go":
                return True
            if st == "abort":
                return False
        except FileNotFoundError:
            return False
        except (OSError, ValueError):
            pass

        if sched_pid > 0 and not pid_is_alive(sched_pid):
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(sleep_dt)


__all__ = [
    "PREWARM_ABORT_EXIT_CODE",
    "PREWARM_GATE_ENV",
    "PREWARM_READY_ENV",
    "await_gpu_turn",
    "cleanup_prewarm_files",
    "create_prewarm_gate",
    "is_card_in_tail",
    "is_job_prewarm_capable",
    "read_prewarm_ready",
    "signal_prewarm_gate",
]
