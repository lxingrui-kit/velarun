#!/usr/bin/env python3
"""Resource-aware multi-GPU DAG batch scheduler (`vr-par`) — v0.14 modular engine.

Coordinates:
  - Manifest DAG dependencies (`after=`, `wait=`, `out=`) & critical-path ranking (`planner`)
  - Multi-dimensional vector bin-packing, GPU exclusive locks & VRAM budget splitting (`admission`)
  - Adaptive micro-batch (`FlexBatchPlugin`) & eval batch (`EvalBatchPlugin`) rungs (`plugin`)
  - Single-authority live hot-eval-bs upshifting (`batch_control`)
  - Pure retry/backoff/recycle/OOM-learning state machine (`retry_policy`)
  - Unified Host-RAM, RSS-growth, Disk, and Deadline watchdog (`sys.guards.ResourceWatchdog`)
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass, field
import json
import os
import re
import secrets
import shutil
import sys
import threading
import time
from typing import Any, Callable

from velarun._primitives import atomic_write_json
from velarun.host import gpu_lock as gpu_lock_mod
from velarun.host import gpu_profile, warm_state
from velarun.logging import runlog
from velarun.notify import feishu as notify
from velarun.scheduler import gpu as gpu_mod
from velarun.scheduler import perf
from velarun.scheduler.admission import (
    GpuLockCoordinator,
    build_gpu_candidates,
    compute_per_process_vram_budget,
    effective_variant_vram,
)
from velarun.scheduler.batch_control import (
    BatchPolicyState,
    EvalBatchController,
    HotEvalState,
    manage_dyn_eval_bs,
)
from velarun.scheduler.budget import DEADLINE_EXIT_CODE, should_stop_for_deadline
from velarun.scheduler.manifest import Job, Manifest, Variant
from velarun.scheduler.monitor import (
    Monitor,
    build_job_telemetry_summary,
    learn_peaks,
    write_job_telemetry_summary,
)
from velarun.scheduler.planner import (
    _solve_card_pack,
    build_edges,
    estimates_s,
    make_span,
    plan_admit,
    ranks_s,
)
from velarun.scheduler.plugin import (
    AdaptiveTaskPlugin,
    DefaultTaskPlugin,
    EvalBatchPlugin,
    FlexBatchPlugin,
    TaskPlugin,
    load_plugin,
)
from velarun.scheduler.process_runner import (
    FLASH_EVICT_EXIT_CODE,
    NOGO_EXIT_CODE,
    OOM_PAT,
    RAM_PRESSURE_RECYCLE_EXIT_CODE,
    TAINTED_RECYCLE_EXIT_CODE,
    is_deterministic_nonretryable_log,
    is_model_load_oom_log,
    is_oom_log,
    is_resident_isolated_failure_log,
    normalize_fail_fast_mode,
    parse_oom_gb,
    run_one,
)
from velarun.scheduler.prewarm_barrier import (
    PREWARM_ABORT_EXIT_CODE,
    PREWARM_GATE_ENV,
    PREWARM_READY_ENV,
    cleanup_prewarm_files,
    create_prewarm_gate,
    is_card_in_tail,
    is_job_prewarm_capable,
    signal_prewarm_gate,
)
from velarun.scheduler.retry_policy import JobRetryState, drop_dead_profile as _drop_dead_profile
from velarun.scheduler.resident_bridge import (
    CoalesceResult,
    coalesce_resident_jobs,
    resolve_job_model_key,
)
from velarun.sys.guards import ResourceWatchdog, WorkerRamSample
from velarun.sys.hw import (
    dynamic_ram_reserve_gb,
    dynamic_vram_reserve_gb,
    gpu_total,
    gpu_used,
    gpus,
    host_avail_ram_gb,
)
from velarun.sys.proc import build_worker_env as task_env
from velarun.worker.ipc_schema import VelarunBypassError
from velarun.worker.nogo import read_nogo_signal, signal_nogo


@dataclass
class SchedOptions:
    """Configuration options for `Scheduler.run()` and `vr-par` CLI."""

    log_dir: str = ""
    timeout_s: float = 14400.0
    step_timeout_s: float = 0.0
    eta_overrun_ratio: float = 0.0
    budget_ratio: float = 0.96
    reserve_gb: float = 0.0
    min_job_gb: float = 1.0
    peak_margin: float = 1.05
    max_per_card: int = 0
    max_same_model_per_card: int = 2
    coalesce_resident: bool = True
    enable_tail_prewarm: bool = True
    prewarm_lead_s: float = 60.0
    oom_retries: int = 2
    retry_backoff_s: float = 2.0
    admit_retry_s: float = 1.0
    sample_s: float = 2.0
    heartbeat_s: float = 30.0
    disk_warn_gb: float = 4.0
    disk_abort_gb: float = 1.5
    no_disk_notify: bool = False
    task_offset: int = 0
    task_total: int = 0
    no_gpu_probe: bool = False
    no_cpu_probe: bool = False
    no_ram_probe: bool = False
    ram_reserve_gb: float = 0.0
    ram_warn_gb: float = 5.0
    ram_recycle_gb: float = 2.5
    ram_growth_alert_gb: float = 12.0
    isolate_worker_tmpdir: bool = True
    max_taint_recycles: int = 8
    total_vram_gb: float | None = None
    gpu_override: list[int] | None = None
    cpu_cap: int = 0
    group_caps: dict[str, int] = field(default_factory=dict)
    profile_path: str = ""
    perf_path: str = ""
    persist_vram_profile: bool = False
    persist_perf_profile: bool = False
    run_id: str = ""
    dry_run: bool = False
    enable_hot_eval_bs: bool = True
    enable_autoprof: bool = False
    enable_warm_state: bool = False
    flash_evict_policy: str = "retry_solo"
    fail_fast: str | None = None  # None -> VR_FAIL_FAST env or default "deterministic" ("deterministic"|"all"|"off")
    start_gap_s: float = 0.0
    starvation_timeout_s: float = 600.0
    max_eval_bs: int = 0
    allow_multilane_upshift: bool = False
    enable_rollout: bool = True
    write_failed_json: bool = True
    exclusive_gpu_lock: bool | None = None
    gpu_lock_timeout_s: float | None = None
    preempt_gpu_lock: bool | None = None
    allow_preempt_gpu_lock: bool | None = None
    offline_if_cached: bool = False
    auto_evict_hf_models: str = "auto"
    failed_log_tail_lines: int = 35
    nogo_check: Callable[[str, bool, int, str, dict[str, Any]], Any] | None = None


@dataclass
class RunResult:
    """Outcome summary returned by `Scheduler.run()`."""

    done: list[tuple[str, float]]
    fails: list[tuple[str, str]]
    skipped: list[str]
    disk_full: bool = False
    deadline_stopped: bool = False
    nogo_triggered: bool = False
    nogo: dict[str, Any] | None = None
    nogo_jobs: list[str] = field(default_factory=list)
    fail_fast_triggered: bool = False
    fail_fast_reason: str = ""
    fail_fast_job: str = ""
    wall_s: float = 0.0
    rc: int = 0
    stats: dict[str, Any] = field(default_factory=dict)


def _read_tail(path: str, max_bytes: int = 16384) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            sz = fh.tell()
            fh.seek(max(0, sz - max_bytes))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _emit_failed_worker_log_tail(
    job_name: str,
    log_path: str,
    reason: str,
    *,
    max_lines: int = 35,
) -> None:
    """Dark-Cockpit failure tail: print last `max_lines` ONLY for permanently failed workers."""
    if max_lines <= 0 or not log_path or not os.path.isfile(log_path):
        return
    tail_raw = _read_tail(log_path, max_bytes=32768)
    lines = [ln for ln in tail_raw.splitlines() if ln.strip()][-int(max_lines) :]
    if not lines:
        return
    bn = os.path.basename(log_path)
    print(f"\n===== [vr-par] FAILED WORKER LOG TAIL: {bn} (job={job_name}, reason={reason}) =====", flush=True)
    print("\n".join(lines), flush=True)
    print(f"===== [vr-par] END FAILED WORKER LOG TAIL: {bn} =====", flush=True)


def _load_vram_profile(path: str, namespace: str | None) -> dict[str, float]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    if namespace and raw.get("_scale") and str(raw.get("_scale")) != str(namespace):
        return {}
    out: dict[str, float] = {}
    for k, v in raw.items():
        if k == "_scale":
            continue
        try:
            fv = float(v)
            if fv > 0:
                out[str(k)] = fv
        except (TypeError, ValueError):
            continue
    return out


def _save_vram_profile(path: str, profile: dict[str, float], namespace: str | None) -> None:
    if not path:
        return
    try:
        doc: dict[str, Any] = dict(sorted(profile.items()))
        if namespace:
            doc["_scale"] = str(namespace)
        atomic_write_json(path, doc, indent=2, sort_keys=True)
    except OSError:
        pass


def _check_done_files(done_paths: list[str], workdir: str) -> list[str]:
    missing: list[str] = []
    for rel in done_paths:
        p = rel if os.path.isabs(rel) else os.path.join(workdir, rel)
        try:
            if not os.path.exists(p) or (os.path.isfile(p) and os.path.getsize(p) <= 0):
                missing.append(rel)
        except OSError:
            missing.append(rel)
    return missing


def _wait_ready(wait_paths: list[str], workdir: str) -> bool:
    return all(os.path.exists(rel if os.path.isabs(rel) else os.path.join(workdir, rel)) for rel in wait_paths)


def _normalize_jobs(jobs: list[tuple[str, float, str] | Job], attrs: dict[str, dict[str, Any]] | None) -> list[Job]:
    attrs_map = attrs or {}
    out: list[Job] = []
    for item in jobs:
        if isinstance(item, Job):
            out.append(item)
            continue
        name, vram, cmd = item
        ad = dict(attrs_map.get(name) or {})

        def _csv(v: Any) -> list[str]:
            if not v:
                return []
            if isinstance(v, (list, tuple)):
                return [str(x).strip().replace("\\", "/") for x in v if str(x).strip()]
            return [x.strip().replace("\\", "/") for x in str(v).split(",") if x.strip()]

        def _b(v: Any) -> bool:
            return str(v or "").strip().lower() in ("1", "true", "yes", "on")

        mpc_val: int | None = None
        if ad.get("mpc") not in (None, ""):
            try:
                mpc_val = int(ad["mpc"])
            except (TypeError, ValueError):
                mpc_val = None
        ram_val = 0.0
        if ad.get("host_ram") not in (None, ""):
            try:
                ram_val = float(ad["host_ram"])
            except (TypeError, ValueError):
                ram_val = 0.0
        out.append(
            Job(
                name=str(name),
                cmd=str(cmd),
                vram_gb=float(vram),
                wait=_csv(ad.get("wait")),
                after=_csv(ad.get("after")),
                cpu=_b(ad.get("cpu")) or float(vram) <= 0.0,
                exclusive=_b(ad.get("exclusive")),
                fixed_batch=_b(ad.get("fixed_batch")),
                host_ram_gb=ram_val,
                out=str(ad.get("out") or "").replace("\\", "/"),
                done=_csv(ad.get("done")),
                group=str(ad.get("group") or ""),
                mpc=mpc_val,
                nogo_scope=str(ad.get("nogo_scope") or "").strip().lower(),
                attrs={k: str(v) for k, v in ad.items()},
            )
        )
    return out


def _validate_eval_plugin_strict(
    job_list: list[Job],
    plug: TaskPlugin,
    attrs_map: dict[str, dict[str, str]],
    *,
    enable_hot_eval_bs: bool,
) -> None:
    """0.0s pre-launch EvalBatchPlugin handshake validation."""
    for j in job_list:
        if j.cpu or j.fixed_batch or str(j.attrs.get("resident_bridge", "")) == "1":
            continue
        has_eval_flag = EvalBatchPlugin.parse_eval_bs(j.cmd) is not None
        matches_eval_sc = bool(hasattr(plug, "matches_eval_script") and plug.matches_eval_script(j.cmd))
        if matches_eval_sc and (not has_eval_flag) and bool(getattr(plug, "require_batch_flag", False)):
            raise VelarunBypassError(
                f"GPU eval job {j.name!r} matched eval_scripts ({j.cmd!r}) but is missing "
                "`--batch-size` / `--eval-bs` (checked at t=0.0s before launch)! "
                "Add `--batch-size <N>` to the command or set `require_batch_flag=False` on EvalBatchPlugin."
            )
        if has_eval_flag or matches_eval_sc:
            if not enable_hot_eval_bs:
                raise VelarunBypassError(
                    f"GPU eval job {j.name!r} carries --batch-size/--eval-bs (or matches eval_scripts) "
                    "but `enable_hot_eval_bs=False`! Disabling live hot eval batch upshift is FORBIDDEN."
                )
            if not (hasattr(plug, "is_hot_eval_bs") and bool(plug.is_hot_eval_bs(j.cmd, attrs_map.get(j.name)))):
                raise VelarunBypassError(
                    f"GPU eval job {j.name!r} carries --batch-size/--eval-bs (or matches eval_scripts) "
                    f"but Scheduler plugin `{type(plug).__name__}` does not enable hot eval upshift! "
                    "Pass `plugin=EvalBatchPlugin()` or `plugin=AdaptiveTaskPlugin()`."
                )


def _normalize_nogo_verdict(raw: Any, *, job: Job) -> dict[str, Any] | None:
    if raw is None or raw is False:
        return None
    default_scope = job.nogo_scope or "run"
    if isinstance(raw, dict):
        if raw.get("triggered") is False:
            return None
        return {
            "triggered": True,
            "scope": str(raw.get("scope") or default_scope).strip().lower(),
            "group": str(raw.get("group") if raw.get("group") is not None else job.group).strip(),
            "job": str(raw.get("job") or job.name),
            "gate": str(raw.get("gate") or "post_job_gate"),
            "reason": str(raw.get("reason") or "dynamic NO-GO triggered"),
            "metrics": dict(raw.get("metrics") or {}),
            "exit_code": NOGO_EXIT_CODE,
            "ts": time.time(),
        }
    if isinstance(raw, tuple) and len(raw) >= 2:
        if not bool(raw[0]):
            return None
        return {
            "triggered": True,
            "scope": default_scope,
            "group": job.group,
            "job": job.name,
            "gate": "post_job_gate",
            "reason": str(raw[1] or "dynamic NO-GO triggered"),
            "metrics": {},
            "exit_code": NOGO_EXIT_CODE,
            "ts": time.time(),
        }
    if isinstance(raw, str) and raw.strip():
        return {
            "triggered": True,
            "scope": default_scope,
            "group": job.group,
            "job": job.name,
            "gate": "post_job_gate",
            "reason": raw.strip(),
            "metrics": {},
            "exit_code": NOGO_EXIT_CODE,
            "ts": time.time(),
        }
    return None


def _sync_ctrl_to_monitor(monitor: Monitor, job_name: str, ctrl: EvalBatchController) -> None:
    """Push worker-confirmed BS, phase, and sub/decode telemetry from `ctrl` to `Monitor`."""
    cur_rec = monitor.active_jobs().get(job_name) or {}
    upd: dict[str, Any] = {}
    if ctrl.cur_bs > 0:
        upd["cur_bs"] = ctrl.cur_bs
    if ctrl.live_bs_reported:
        upd["live_bs"] = ctrl.last_live_bs
    if ctrl.last_total_items > 0:
        upd["remaining_items"] = ctrl.last_total_items
    phase_switched = False
    if ctrl.last_phase:
        old_phase = str(cur_rec.get("phase") or "")
        if ctrl.last_phase != old_phase:
            phase_switched = True
            upd.update({
                "phase": ctrl.last_phase,
                "phase_started": time.monotonic(),
                "gen_tokens": 0,
                "decode_steps": 0,
                "tps": 0.0,
                "sub_done": 0,
                "sub_total": 0,
                "sub_open": False,
                "sub_unit": "",
            })
            if old_phase and str(cur_rec.get("done_phase") or "") == old_phase:
                upd["done"] = None
                upd["total"] = None
    if ctrl.gen_tokens > 0:
        upd["gen_tokens"] = ctrl.gen_tokens
    if ctrl.decode_steps > 0:
        upd["decode_steps"] = ctrl.decode_steps
    if ctrl.last_tokens_per_sec > 0.0:
        upd["tps"] = ctrl.last_tokens_per_sec
    if ctrl.sub_done > 0:
        upd.update({
            "sub_done": ctrl.sub_done,
            "sub_total": ctrl.sub_total,
            "sub_open": ctrl.sub_open,
            "sub_unit": ctrl.sub_unit or "sub",
            "sub_source": "ack",
        })
    elif (not phase_switched) and str(cur_rec.get("sub_source") or "") == "ack" and int(cur_rec.get("sub_done") or 0) > 0:
        upd.update({"sub_done": 0, "sub_total": 0, "sub_open": False})
    if upd:
        monitor.update_job(job_name, **upd)


def run_batch(
    jobs: list[tuple[str, float, str] | Job],
    total_vram_gb: float,
    log_dir: str,
    timeout_s: float = 14400.0,
    *,
    stats: dict[str, Any] | None = None,
    runner: Callable[..., tuple[str, bool, float, str, int, int]] | None = None,
    free_probe: Callable[[], dict[int, float]] | None = gpu_used,
    cpu_probe: bool = True,
    ram_probe: Callable[[], float | None] | None = None,
    disk_probe: Callable[[], float] | None = None,
    disk_warn_gb: float = 4.0,
    disk_abort_gb: float = 1.5,
    disk_notify: bool = True,
    budget_ratio: float = 0.96,
    reserve_gb: float = 0.0,
    ram_reserve_gb: float = 0.0,
    ram_warn_gb: float = 5.0,
    ram_recycle_gb: float = 2.5,
    ram_growth_alert_gb: float = 12.0,
    isolate_worker_tmpdir: bool = True,
    max_taint_recycles: int = 8,
    min_job_gb: float = 1.0,
    peak_margin: float = 1.05,
    max_per_card: int = 0,
    max_same_model_per_card: int = 2,
    coalesce_resident: bool = True,
    enable_tail_prewarm: bool = True,
    prewarm_lead_s: float = 60.0,
    oom_retries: int = 2,
    retry_backoff_s: float = 2.0,
    admit_retry_s: float = 1.0,
    sample_s: float = 2.0,
    heartbeat_s: float = 30.0,
    step_timeout_s: float = 0.0,
    eta_overrun_ratio: float = 0.0,
    profile: dict[str, float] | None = None,
    profile_path: str = "",
    perf_profile: dict | None = None,
    perf_path: str = "",
    attrs: dict[str, dict[str, Any]] | None = None,
    group_caps: dict[str, int] | None = None,
    gpu_ids: list[int] | None = None,
    gpu_name: str = "",
    cpu_cap: int = 0,
    workdir: str | None = None,
    plugin: TaskPlugin | None = None,
    run_id: str = "",
    enable_hot_eval_bs: bool = True,
    enable_autoprof: bool = False,
    enable_warm_state: bool = False,
    flash_evict_policy: str = "retry_solo",
    fail_fast: str | None = None,
    start_gap_s: float = 0.0,
    starvation_timeout_s: float = 600.0,
    max_eval_bs: int = 0,
    allow_multilane_upshift: bool = False,
    enable_rollout: bool = True,
    write_failed_json: bool = True,
    exclusive_gpu_lock: bool | None = None,
    gpu_lock_timeout_s: float | None = None,
    preempt_gpu_lock: bool | None = None,
    allow_preempt_gpu_lock: bool | None = None,
    offline_if_cached: bool = False,
    auto_evict_hf_models: str = "auto",
    failed_log_tail_lines: int = 35,
    task_offset: int = 0,
    task_total: int = 0,
    on_job_done: Callable[[str, bool, float, int], None] | None = None,
    nogo_check: Callable[[str, bool, int, str, dict[str, Any]], Any] | None = None,
) -> tuple[list[tuple[str, float]], list[tuple[str, str]]]:
    """Run a batch of DAG jobs with dynamic VRAM/RAM/CPU packing, OOM learning, live eval upshifting, and NO-GO gates."""
    t_batch0 = time.monotonic()
    plug = plugin or DefaultTaskPlugin()
    root = os.path.abspath(workdir or os.getcwd())
    os.makedirs(log_dir, exist_ok=True)
    st = stats if stats is not None else {}
    for k, default in (
        ("skipped", []),
        ("disk_full", False),
        ("deadline_stopped", False),
        ("nogo_triggered", False),
        ("nogo", None),
        ("nogo_jobs", []),
        ("nogo_groups", []),
        ("fail_fast_mode", ""),
        ("fail_fast_triggered", False),
        ("fail_fast_reason", ""),
        ("fail_fast_job", ""),
        ("oom_events", 0),
        ("hot_upshifts", 0),
        ("taint_recycles", 0),
        ("ram_recycles", 0),
        ("gpu_preempts", 0),
        ("evicted_hf_models", []),
        ("resident_coalesced_waves", 0),
        ("resident_coalesced_members", 0),
        ("duplicate_cli_model_groups", {}),
        ("tail_prewarms", 0),
    ):
        st.setdefault(k, default)

    eff_fail_fast = normalize_fail_fast_mode(fail_fast)
    st["fail_fast_mode"] = eff_fail_fast

    nogo_signal_path = os.path.join(log_dir, ".vr_nogo.json")
    nogo_verdict_path = os.path.join(log_dir, "nogo_verdict.json")
    for stale_p in (nogo_signal_path, nogo_verdict_path):
        if os.path.isfile(stale_p):
            try:
                os.remove(stale_p)
            except OSError:
                pass

    orig_job_list = _normalize_jobs(jobs, attrs)
    orig_attrs_map = {j.name: j.to_attr_dict() for j in orig_job_list}
    orig_edges = build_edges(orig_job_list, orig_attrs_map, plugin=plug)

    if coalesce_resident:
        coalesce_res = coalesce_resident_jobs(
            orig_job_list,
            edges=orig_edges,
            log_dir=log_dir,
            root=root,
            plugin=plug,
            write_specs=True,
        )
    else:
        coalesce_res = CoalesceResult(
            jobs=orig_job_list,
            edges=orig_edges,
            rank_edges=orig_edges,
            orig_jobs_by_name={j.name: j for j in orig_job_list},
        )

    st["resident_coalesced_waves"] = int(coalesce_res.coalesced_wave_count)
    st["resident_coalesced_members"] = int(coalesce_res.coalesced_member_count)
    if coalesce_res.duplicate_cli_groups:
        st["duplicate_cli_model_groups"] = {k: list(v) for k, v in coalesce_res.duplicate_cli_groups.items()}
        cap_note = f" (capped at {int(max_same_model_per_card)}/card)" if int(max_same_model_per_card) > 0 else ""
        for _mdl_lbl, _jnames in list(coalesce_res.duplicate_cli_groups.items())[:4]:
            print(
                runlog.paint(
                    f"[vr-par][RESIDENT-HINT] {len(_jnames)} black-box CLI job(s) share model={_mdl_lbl!r}{cap_note} "
                    "— declare Job(entry='mod:fn', resident_group=...) for 1-process zero-copy weight sharing.",
                    "yellow",
                ),
                flush=True,
            )

    job_list = coalesce_res.jobs
    for j in job_list:
        for stale_name in (f"{j.name}.log", f"{j.name}.prof.json", f"{j.name}_gpu_telemetry_summary.json"):
            sp = os.path.join(log_dir, stale_name)
            if os.path.isfile(sp):
                try:
                    os.remove(sp)
                except OSError:
                    pass

    by_name = {j.name: j for j in job_list}
    attrs_map = {j.name: j.to_attr_dict() for j in job_list}
    edges = coalesce_res.edges
    rank_edges = coalesce_res.rank_edges

    scale = plug.profile_namespace()
    prof = profile if profile is not None else _load_vram_profile(profile_path, scale)
    pprof = perf_profile if perf_profile is not None else (perf.load(perf_path) if perf_path else perf.new_profile())

    if gpu_ids:
        card_ids = list(gpu_ids)
        card_totals = {g: float(total_vram_gb) for g in card_ids}
        g_name = gpu_name or "GPU"
    else:
        detected = gpus() if (free_probe is not None and total_vram_gb <= 0) else []
        if detected:
            card_ids = [idx for idx, _, _ in detected]
            card_totals = {idx: tot for idx, _, tot in detected}
            g_name = gpu_name or detected[0][1]
        else:
            card_ids = [0]
            card_totals = {0: max(1.0, float(total_vram_gb))}
            g_name = gpu_name or "GPU"

    eff_reserve = float(reserve_gb) if float(reserve_gb) > 0 else dynamic_vram_reserve_gb(min(card_totals.values()), platform_floor=True)
    budget_by_card = {g: max(1.0, min(tot * float(budget_ratio), tot - eff_reserve)) for g, tot in card_totals.items()}

    gpu_sig = f"{g_name}:{int(min(card_totals.values()))}G"
    warm_eval_safe: dict[str, int] = {}
    warm_oom_caps: dict[str, int] = {}
    warm_oom_ctx: dict[str, dict[str, Any]] = {}
    warm_max_tokens: dict[str, int] = {}
    if enable_warm_state and warm_state.enabled():
        wdoc = warm_state.load_warm_state(gpu_sig=gpu_sig, namespace=scale or "")
        for k, v in (wdoc.get("vram_peaks") or {}).items():
            try:
                if float(v) > float(prof.get(k, 0.0)):
                    prof[k] = float(v)
            except (TypeError, ValueError):
                pass
        warm_eval_safe = {str(k): int(v) for k, v in (wdoc.get("eval_bs_safe") or {}).items() if int(v or 0) > 0}
        warm_oom_caps = {str(k): int(v) for k, v in (wdoc.get("oom_caps") or {}).items() if int(v or 0) > 0}
        warm_max_tokens = {str(k): int(v) for k, v in (wdoc.get("max_active_tokens") or {}).items() if int(v or 0) > 0}
        warm_oom_ctx = {str(k): dict(v) for k, v in (wdoc.get("oom_context") or {}).items() if isinstance(v, dict)}

    if runner is None:
        _validate_eval_plugin_strict(job_list, plug, attrs_map, enable_hot_eval_bs=enable_hot_eval_bs)

    variants_by_job: dict[str, list[Variant]] = {}
    base_fam: dict[str, str] = {}
    for j in job_list:
        vlist = list(plug.variants(j, scale))
        lock = plug.resume_lock(j, root)
        if lock is not None:
            locked = [v for v in vlist if v.micro_bs == lock[0] and v.grad_accum == lock[1]]
            if locked:
                vlist = locked
        variants_by_job[j.name] = vlist
        base_fam[j.name] = vlist[0].family if vlist else plug.shape_key(j.cmd, scale)

    est = estimates_s(job_list, pprof, g_name, base_fam)
    rk = ranks_s(rank_edges, est)
    max_rk = max(rk.values(), default=1.0) or 1.0

    _disk_fn = disk_probe if disk_probe is not None else (lambda: gpu_mod.disk_avail_gb(root))
    _ram_fn = ram_probe if ram_probe is not None else (host_avail_ram_gb if os.name == "posix" else (lambda: None))
    _used_fn = free_probe if free_probe is not None else None
    eff_task_total = (
        int(task_total)
        if int(task_total) > 0
        else (len(orig_job_list) if coalesce_res.coalesced_wave_count > 0 else 0)
    )

    monitor = Monitor(
        sample_s=sample_s,
        gpu_used_probe=_used_fn,
        gpu_util_probe=(gpu_mod.gpu_util if _used_fn is gpu_used else None),
        gpu_metrics_probe=(gpu_mod.gpu_metrics if _used_fn is gpu_used else None),
        smi_apps_probe=(gpu_mod.smi_apps if (_used_fn is gpu_used and os.name == "posix") else None),
        disk_probe=_disk_fn,
        ram_probe=_ram_fn,
        active_snapshot_path=os.path.join(log_dir, ".active_jobs.json") if sample_s > 0 else None,
        task_offset=int(task_offset),
        task_total=eff_task_total,
    )
    monitor.start()

    watchdog = ResourceWatchdog(
        ram_warn_gb=ram_warn_gb,
        ram_recycle_gb=ram_recycle_gb,
        ram_growth_alert_gb=ram_growth_alert_gb,
        ram_min_interval_s=max(0.25, min(2.0, float(sample_s or 1.0))),
        disk_warn_gb=disk_warn_gb,
        disk_abort_gb=disk_abort_gb,
        label="vr-par",
    )
    retry_st = JobRetryState()

    lock_coord = GpuLockCoordinator(
        enabled=(bool(exclusive_gpu_lock) if exclusive_gpu_lock is not None else (runner is None)) and (not gpu_lock_mod.gpu_lock_disabled()),
        timeout_s=gpu_lock_mod.default_gpu_lock_wait_sec(gpu_lock_timeout_s),
        preempt=gpu_lock_mod.default_gpu_lock_preempt(preempt_gpu_lock),
        allow_preempt=gpu_lock_mod.default_gpu_lock_allow_preempt(allow_preempt_gpu_lock),
        smi_apps_fn=lambda: gpu_mod.smi_apps(),
    )

    evict_mode = str(auto_evict_hf_models or "auto").strip().lower()
    if evict_mode in ("off", "0", "false", "no", "none"):
        eff_auto_evict_models = False
    elif evict_mode in ("always", "1", "true", "yes", "on"):
        eff_auto_evict_models = True
    else:
        try:
            from velarun.host.detector import is_local as _is_local_host

            eff_auto_evict_models = not _is_local_host()
        except Exception:
            eff_auto_evict_models = False

    job_model_keys: dict[str, str] = {}
    for j in job_list:
        mk_j = resolve_job_model_key(j, plug)
        if mk_j:
            job_model_keys[j.name] = mk_j
    launched_models: set[str] = set()
    evicted_models: set[str] = set()

    pending: list[str] = [j.name for j in job_list]
    done_list: list[tuple[str, float]] = []
    done_set: set[str] = set()
    fail_list: list[tuple[str, str]] = []
    fail_set: set[str] = set()
    skipped_set: set[str] = set()

    inflight: dict[Future, dict[str, Any]] = {}
    prewarming_by_card: dict[int, dict[str, Any]] = {}
    acct_used: dict[int, float] = {g: 0.0 for g in card_ids}
    running_cnt: dict[int, int] = {g: 0 for g in card_ids}
    running_models: dict[int, set[str]] = {g: set() for g in card_ids}
    running_groups: dict[str, int] = {}
    running_cpu_jobs = 0
    last_launch_ts: dict[int, float] = {}
    starve_since: float | None = None
    g_caps = dict(group_caps or {})
    pool = ThreadPoolExecutor(max_workers=max(4, len(card_ids) * 6 + max(2, cpu_cap or 4)))
    last_hb_log = time.monotonic()
    hb_tick_n = 0
    nogo_groups_killed: set[str] = set()
    nogo_applied_run = False

    def _reap_exhausted_models() -> None:
        if not eff_auto_evict_models or not launched_models:
            return
        still_needed = {job_model_keys[nm] for nm in pending if nm in job_model_keys}
        still_needed |= {job_model_keys[m["name"]] for m in inflight.values() if m["name"] in job_model_keys}
        dead = sorted(launched_models - still_needed - evicted_models)
        if not dead:
            return
        from velarun.models.download import evict_hf_model_cache

        allow_loc = evict_mode in ("always", "1", "true", "yes", "on")
        for mk_dead in dead:
            evicted_models.add(mk_dead)
            try:
                removed = evict_hf_model_cache(mk_dead, allow_local=allow_loc, tag="[vr-par][model-raii]")
                if removed:
                    st["evicted_hf_models"].extend(removed)
            except Exception:
                pass

    def _apply_nogo(payload: dict[str, Any], *, source_job: str | None = None) -> None:
        nonlocal nogo_applied_run
        scope = str(payload.get("scope") or "run").strip().lower()
        if scope not in ("run", "group", "job"):
            scope = "run"
        jname = str(payload.get("job") or source_job or "").strip()
        grp = str(payload.get("group") or (by_name[jname].group if jname in by_name else "")).strip()
        if scope == "group" and not grp:
            scope = "run"
        gate_nm = str(payload.get("gate") or "nogo")
        reason = str(payload.get("reason") or "dynamic NO-GO triggered")
        clean_payload = {
            "triggered": True,
            "scope": scope,
            "group": grp,
            "job": jname,
            "gate": gate_nm,
            "reason": reason,
            "metrics": dict(payload.get("metrics") or {}),
            "exit_code": NOGO_EXIT_CODE,
            "ts": float(payload.get("ts") or time.time()),
        }
        if jname and jname not in st["nogo_jobs"]:
            st["nogo_jobs"].append(jname)
        if st.get("nogo") is None or scope == "run":
            st["nogo"] = clean_payload
        try:
            atomic_write_json(nogo_verdict_path, clean_payload, indent=2)
        except OSError:
            pass
        grp_tag = f" group={grp}" if grp else ""
        print(runlog.paint(f"[vr-par] [NO-GO] scope={scope}{grp_tag} job={jname or '?'} gate={gate_nm} -> {reason}", "yellow"), flush=True)
        if scope == "run":
            st["nogo_triggered"] = True
            nogo_applied_run = True
            _abort_all_prewarms()
            for nm in list(pending):
                _mark_pending_skipped(nm)
            for m_inf in inflight.values():
                if not m_inf.get("nogo_cancelled"):
                    m_inf["nogo_cancelled"] = True
                    m_inf["cancel_event"].set()
        elif scope == "group":
            if grp not in nogo_groups_killed:
                nogo_groups_killed.add(grp)
                st["nogo_groups"].append(grp)
            for nm in list(pending):
                if by_name[nm].group == grp:
                    _mark_pending_skipped(nm)
            for m_inf in inflight.values():
                if m_inf["job"].group == grp and not m_inf.get("nogo_cancelled"):
                    m_inf["nogo_cancelled"] = True
                    m_inf["cancel_event"].set()
        elif scope == "job" and jname:
            skipped_set.add(jname)

    def _poll_live_nogo() -> None:
        sig = read_nogo_signal(nogo_signal_path)
        if sig is None:
            return
        sig_scope = str(sig.get("scope") or "run").strip().lower()
        if sig_scope == "run" and not nogo_applied_run:
            _apply_nogo(sig)
            return
        gs = sig.get("group_signals")
        if isinstance(gs, dict):
            for g_nm, g_doc in gs.items():
                if g_nm and g_nm not in nogo_groups_killed and isinstance(g_doc, dict):
                    _apply_nogo(g_doc)
        elif sig_scope == "group":
            g_nm = str(sig.get("group") or "").strip()
            if g_nm and g_nm not in nogo_groups_killed:
                _apply_nogo(sig)

    def _expand_coalesced_outcome(
        synth_job: Job,
        *,
        ok: bool,
        elapsed_s: float,
        log_path: str,
        rc: int,
        fail_reason: str = "",
    ) -> None:
        """Expand a completed or permanently failed resident-bridge wave into member-level outcomes."""
        grp = coalesce_res.groups_by_synth[synth_job.name]
        rep: dict[str, Any] | None = None
        if grp.report_path and os.path.isfile(grp.report_path):
            try:
                with open(grp.report_path, encoding="utf-8") as fh:
                    raw_rep = json.load(fh)
                if isinstance(raw_rep, dict):
                    rep = raw_rep
            except (OSError, ValueError):
                rep = None

        done_dur: dict[str, float] = {}
        skip_up: set[str] = set()
        failed_map: dict[str, str] = {}
        if rep is not None:
            for item in rep.get("completed") or ():
                if isinstance(item, dict) and item.get("name"):
                    done_dur[str(item["name"])] = round(float(item.get("elapsed_s") or 0.0), 3)
            for nm_sd in rep.get("skipped_done") or ():
                done_dur.setdefault(str(nm_sd), 0.0)
            for nm_su in rep.get("skipped_upstream") or ():
                skip_up.add(str(nm_su))
            for k_f, v_f in (rep.get("failed") or {}).items():
                failed_map[str(k_f)] = str(v_f)
        elif ok:
            per_m = round(elapsed_s / max(1, len(grp.member_names)), 3)
            for m_nm in grp.member_names:
                done_dur[m_nm] = per_m
        else:
            for m_nm in grp.member_names:
                failed_map[m_nm] = fail_reason or f"rc={rc}"

        any_member_failed = False
        for m_nm in grp.member_names:
            orig_j = coalesce_res.orig_jobs_by_name.get(m_nm, synth_job)
            if m_nm in done_dur:
                miss_m = _check_done_files(orig_j.done, root) if orig_j.done else []
                if miss_m:
                    any_member_failed = True
                    rsn = f"missing done file(s): {','.join(miss_m)}"
                    if m_nm not in fail_set:
                        fail_list.append((m_nm, rsn))
                        fail_set.add(m_nm)
                    if on_job_done:
                        on_job_done(m_nm, False, done_dur[m_nm], 1)
                else:
                    if m_nm not in done_set:
                        done_list.append((m_nm, done_dur[m_nm]))
                        done_set.add(m_nm)
                    if on_job_done:
                        on_job_done(m_nm, True, done_dur[m_nm], 0)
                    verdict_doc: dict[str, Any] | None = None
                    if callable(orig_j.nogo_gate):
                        verdict_doc = _normalize_nogo_verdict(
                            orig_j.nogo_gate({
                                "job": m_nm, "group": orig_j.group, "elapsed_s": done_dur[m_nm],
                                "log_path": log_path, "out": orig_j.out, "done": list(orig_j.done),
                                "workdir": root, "stats": st,
                            }),
                            job=orig_j,
                        )
                    if verdict_doc is None and callable(nogo_check):
                        verdict_doc = _normalize_nogo_verdict(nogo_check(m_nm, True, 0, log_path, st), job=orig_j)
                    if verdict_doc is not None:
                        signal_nogo(
                            verdict_doc["reason"], gate=verdict_doc["gate"], scope=verdict_doc["scope"],
                            group=verdict_doc["group"], job=verdict_doc["job"], metrics=verdict_doc.get("metrics"),
                            signal_path=nogo_signal_path, exit_process=False,
                        )
                        _apply_nogo(verdict_doc, source_job=m_nm)
            elif m_nm in skip_up:
                if m_nm not in skipped_set:
                    skipped_set.add(m_nm)
                    st["skipped"].append(m_nm)
            else:
                any_member_failed = True
                rsn = failed_map.get(m_nm) or fail_reason or f"rc={rc}"
                if m_nm not in fail_set:
                    fail_list.append((m_nm, rsn))
                    fail_set.add(m_nm)
                if on_job_done:
                    on_job_done(m_nm, False, 0.0, rc or 1)

        if any_member_failed or not ok:
            fail_set.add(synth_job.name)
        else:
            done_set.add(synth_job.name)

    def _mark_pending_skipped(nm: str) -> None:
        if nm in pending:
            pending.remove(nm)
        skipped_set.add(nm)
        if nm in coalesce_res.groups_by_synth:
            for m_nm in coalesce_res.groups_by_synth[nm].member_names:
                skipped_set.add(m_nm)
                if m_nm not in st["skipped"]:
                    st["skipped"].append(m_nm)
        else:
            if nm not in st["skipped"]:
                st["skipped"].append(nm)

    def _prune_orphans() -> None:
        changed = True
        while changed:
            changed = False
            for nm in list(pending):
                if edges.get(nm, set()) & (fail_set | skipped_set):
                    j = by_name[nm]
                    if not j.wait or not _wait_ready(j.wait, root):
                        _mark_pending_skipped(nm)
                        changed = True

    def _abort_all_prewarms() -> None:
        for _d_pw, _m_pw in list(prewarming_by_card.items()):
            _m_pw["prewarm_aborted"] = True
            signal_prewarm_gate(str(_m_pw.get("gate_path") or ""), "abort")

    def _promote_prewarm_job(dev: int) -> bool:
        """Promote a CPU/IO-prewarmed job on `dev` to active GPU ownership and release its barrier."""
        meta_pw = prewarming_by_card.pop(dev, None)
        if meta_pw is None:
            return False
        fut_pw: Future = meta_pw["fut"]
        if fut_pw.done():
            # Already exited before promotion; let main loop reap it cleanly.
            prewarming_by_card[dev] = meta_pw
            return False
        job_pw: Job = meta_pw["job"]
        cost_pw = float(meta_pw["cost"])
        var_pw: Variant = meta_pw["variant"]
        ctrl_pw = meta_pw["ctrl"]
        meta_pw["prewarm"] = False
        meta_pw["started"] = time.monotonic()
        meta_pw["lanes_at_start"] = 1
        acct_used[dev] = acct_used.get(dev, 0.0) + cost_pw
        running_cnt[dev] = running_cnt.get(dev, 0) + 1
        mk_pw = job_model_keys.get(job_pw.name)
        if mk_pw:
            running_models[dev].add(mk_pw)
            launched_models.add(mk_pw)
        if job_pw.group:
            running_groups[job_pw.group] = running_groups.get(job_pw.group, 0) + 1
        inflight[fut_pw] = meta_pw
        monitor.register_job(
            job_pw.name,
            {
                "gpu": dev, "started": meta_pw["started"], "started_wall": time.time(),
                "vram_est": cost_pw, "live_peak_gb": 0.0, "eval_ctrl": ctrl_pw,
                "cur_bs": ctrl_pw.cur_bs if ctrl_pw else (var_pw.micro_bs or None),
            },
        )
        last_launch_ts[dev] = time.monotonic()
        signal_prewarm_gate(str(meta_pw.get("gate_path") or ""), "go")
        return True

    def _submit_job(
        job: Job,
        dev: int,
        var: Variant,
        cost_gb: float,
        *,
        vram_budget_gb: float | None = None,
        prewarm_mode: bool = False,
    ) -> None:
        nonlocal running_cpu_jobs
        ctrl: EvalBatchController | None = None
        hot_st: BatchPolicyState | None = None
        launch_cmd = var.cmd
        warm_bs_override: int | None = None
        is_hot = (
            enable_hot_eval_bs
            and (not job.cpu)
            and (not job.fixed_batch)
            and hasattr(plug, "is_hot_eval_bs")
            and bool(plug.is_hot_eval_bs(var.cmd, attrs_map.get(job.name)))
        )
        if is_hot and runner is None:
            has_cli_bs = EvalBatchPlugin.parse_eval_bs(var.cmd) is not None
            base_bs = var.eval_bs or var.micro_bs or 1
            init_bs = max(base_bs, warm_eval_safe.get(var.profile_key, base_bs))
            if var.profile_key in warm_oom_caps and warm_oom_caps[var.profile_key] <= init_bs:
                init_bs = max(1, warm_oom_caps[var.profile_key] - 1)
            if has_cli_bs and init_bs != base_bs:
                launch_cmd = EvalBatchPlugin.rewrite_eval_bs(var.cmd, init_bs)
                warm_bs_override = init_bs
            elif (not has_cli_bs) and init_bs > 1:
                warm_bs_override = init_bs
            ctrl = EvalBatchController(job.name, init_bs, ctrl_dir=log_dir, max_bs=max_eval_bs)
            if var.profile_key in warm_oom_caps:
                ctrl.oom_cap_bs = warm_oom_caps[var.profile_key]
            if var.profile_key in warm_oom_ctx:
                ctrl.restore_oom_context(warm_oom_ctx[var.profile_key])
            hot_st = BatchPolicyState()

        hs_path: str | None = None
        sched_pid_val: int | None = ctrl.sched_pid if ctrl is not None else None
        sched_tok_val: str | None = ctrl.sched_token if ctrl is not None else None
        if ctrl is None and (not job.cpu) and runner is None:
            sched_pid_val = os.getpid()
            sched_tok_val = secrets.token_hex(16)
            safe_j = re.sub(r"[^A-Za-z0-9._-]+", "_", job.name)[:64]
            hs_path = os.path.join(log_dir, f".vr_sched_hs_{safe_j}_{sched_pid_val}.json")
            try:
                atomic_write_json(
                    hs_path,
                    {
                        "job": job.name,
                        "scheduler_pid": sched_pid_val,
                        "token": sched_tok_val,
                        "fixed_batch": bool(job.fixed_batch),
                        "ts": time.time(),
                    },
                )
            except OSError:
                hs_path = None

        autoprof_out = os.path.join(log_dir, f"{job.name}.prof.json") if enable_autoprof else None
        worker_tmpdir: str | None = None
        if isolate_worker_tmpdir and runner is None:
            safe_tmp = re.sub(r"[^A-Za-z0-9._-]+", "_", job.name)[:48]
            worker_tmpdir = os.path.join(log_dir, f".vr_tmp_{safe_tmp}_{secrets.token_hex(4)}")
            try:
                os.makedirs(worker_tmpdir, exist_ok=True)
            except OSError:
                worker_tmpdir = None

        cancel_ev, ram_recycle_ev = threading.Event(), threading.Event()
        env = task_env(
            device=None if job.cpu else dev,
            cpu=job.cpu,
            eval_bs_ctrl_path=ctrl.ctrl_path if ctrl else None,
            sched_pid=sched_pid_val,
            sched_token=sched_tok_val,
            sched_handshake_path=hs_path,
            nogo_signal_path=nogo_signal_path,
            nogo_job=job.name,
            nogo_scope=job.nogo_scope or None,
            nogo_group=job.group or None,
            autoprof_out=autoprof_out,
            autoprof_job=job.name,
            autoprof_root=root,
            worker_tmpdir=worker_tmpdir,
            offline_if_cached=offline_if_cached,
            model_hint=job_model_keys.get(job.name),
            vram_budget_gb=vram_budget_gb,
        )
        if var.profile_key in warm_max_tokens and warm_max_tokens[var.profile_key] > 0:
            env.setdefault("VR_WARM_MAX_ACTIVE_TOKENS", str(warm_max_tokens[var.profile_key]))
        if warm_bs_override is not None:
            env["VR_WARM_EVAL_BS"] = str(int(warm_bs_override))
        env["VR_FAIL_FAST"] = eff_fail_fast
        gate_path: str | None = None
        ready_path: str | None = None
        if prewarm_mode and (not job.cpu) and runner is None:
            gate_path, ready_path = create_prewarm_gate(log_dir, job.name)
            env[PREWARM_GATE_ENV] = gate_path
            env[PREWARM_READY_ENV] = ready_path
        if (not job.cpu) and dev in lock_coord.held_locks:
            env[gpu_lock_mod.GPU_LOCK_HELD_ENV] = gpu_lock_mod.format_held_env_value(
                lock_coord.held_locks[dev], env.get(gpu_lock_mod.GPU_LOCK_HELD_ENV)
            )

        def _on_hb(jname: str, hb: dict[str, Any]) -> None:
            new_phase = str(hb.get("phase") or "")
            cur_rec = monitor.active_jobs().get(jname) or {}
            now_m = time.monotonic()
            fields: dict[str, Any] = {"cur_bs": hb.get("bs") or (ctrl.cur_bs if ctrl else None)}
            if hb.get("done") is not None and hb.get("total"):
                new_done = int(hb["done"])
                old_done = cur_rec.get("done")
                fields.update({"done": new_done, "total": int(hb["total"]), "done_phase": new_phase})
                if old_done is None or new_done != int(old_done):
                    fields["done_changed_at"] = now_m
            if hb.get("sub_done") is not None:
                fields.update({
                    "sub_done": int(hb.get("sub_done") or 0),
                    "sub_total": int(hb.get("sub_total") or 0),
                    "sub_open": bool(hb.get("sub_open", False)),
                    "sub_source": "hb",
                })
                if hb.get("sub_unit"):
                    fields["sub_unit"] = str(hb["sub_unit"])
            elif hb.get("done") is not None and cur_rec.get("done") is not None and int(hb["done"]) > int(cur_rec["done"]) and str(cur_rec.get("sub_source") or "") == "hb":
                fields.update({"sub_done": 0, "sub_total": 0, "sub_open": False})
            if hb.get("gen_tokens") is not None:
                fields["gen_tokens"] = max(int(cur_rec.get("gen_tokens") or 0), int(hb.get("gen_tokens") or 0))
            if hb.get("tps") is not None and float(hb.get("tps") or 0.0) > 0.0:
                fields["tps"] = float(hb["tps"])
            ack_phase = str(ctrl.last_phase or "") if ctrl else ""
            if new_phase and (not ack_phase or new_phase == ack_phase):
                fields["phase"] = new_phase
                if new_phase != str(cur_rec.get("phase") or ""):
                    fields["phase_started"] = now_m
            monitor.update_job(jname, **fields)

        def _on_graph_mode(jname: str, mode: str) -> None:
            if str(mode or "").strip():
                monitor.update_job(jname, graph_mode=str(mode).strip().lower())

        def _on_chain_task(jname: str, idx: int, total: int, task_name: str, is_fail: bool) -> None:
            cur_rec = monitor.active_jobs().get(jname) or {}
            if is_fail:
                monitor.update_job(jname, chain_fail=int(cur_rec.get("chain_fail") or 0) + 1)
                return
            if ctrl is not None:
                ctrl.reset_task_telemetry()
            monitor.update_job(
                jname,
                chain_idx=int(idx), chain_total=int(total), chain_task=str(task_name),
                phase="", phase_started=time.monotonic(), done=None, total=None, done_phase="",
                sub_done=0, sub_total=0, sub_open=False, sub_unit="",
                gen_tokens=0, decode_steps=0, tps=0.0, live_bs=0, remaining_items=0,
            )

        def _on_pid(jname: str, child_pid: int) -> None:
            sid_v = gpu_mod.sid_of(child_pid) if os.name == "posix" else None
            monitor.update_job(jname, pid=int(child_pid), sid=int(sid_v or 0))

        if runner is not None:
            fut = pool.submit(runner, job.name, launch_cmd, log_dir, timeout_s)
        else:
            fut = pool.submit(
                run_one, job.name, launch_cmd, log_dir, timeout_s,
                env=env, cwd=root, step_timeout_s=step_timeout_s, eta_overrun_ratio=eta_overrun_ratio,
                eval_ctrl=ctrl, on_heartbeat=_on_hb, on_graph_mode=_on_graph_mode,
                on_chain_task=_on_chain_task, on_pid=_on_pid,
                cancel_event=cancel_ev, ram_recycle_event=ram_recycle_ev,
            )

        if prewarm_mode and (not job.cpu):
            meta_pw = {
                "fut": fut, "name": job.name, "job": job, "gpu": dev, "variant": var,
                "cost": cost_gb, "vram_budget_gb": vram_budget_gb, "started": time.monotonic(),
                "ctrl": ctrl, "hot_state": hot_st, "lanes_at_start": 1,
                "hs_path": hs_path, "worker_tmpdir": worker_tmpdir,
                "gate_path": gate_path, "ready_path": ready_path,
                "cancel_event": cancel_ev, "ram_recycle_event": ram_recycle_ev,
                "ram_recycle_requested": False, "nogo_cancelled": False, "gpu_preempted": False,
                "prewarm": True, "prewarm_aborted": False,
            }
            prewarming_by_card[dev] = meta_pw
            return

        lanes_now = 1
        if job.cpu:
            running_cpu_jobs += 1
        else:
            acct_used[dev] = acct_used.get(dev, 0.0) + cost_gb
            running_cnt[dev] = running_cnt.get(dev, 0) + 1
            lanes_now = running_cnt[dev]
            mk = job_model_keys.get(job.name)
            if mk:
                running_models[dev].add(mk)
        if job.group:
            running_groups[job.group] = running_groups.get(job.group, 0) + 1
        if job.name in job_model_keys:
            launched_models.add(job_model_keys[job.name])

        meta = {
            "fut": fut, "name": job.name, "job": job, "gpu": -1 if job.cpu else dev, "variant": var,
            "cost": cost_gb, "vram_budget_gb": vram_budget_gb, "started": time.monotonic(),
            "ctrl": ctrl, "hot_state": hot_st, "lanes_at_start": lanes_now,
            "hs_path": hs_path, "worker_tmpdir": worker_tmpdir,
            "gate_path": gate_path, "ready_path": ready_path,
            "cancel_event": cancel_ev, "ram_recycle_event": ram_recycle_ev,
            "ram_recycle_requested": False, "nogo_cancelled": False, "gpu_preempted": False,
            "prewarm": False, "prewarm_aborted": False,
        }
        inflight[fut] = meta
        monitor.register_job(
            job.name,
            {
                "gpu": meta["gpu"], "started": meta["started"], "started_wall": time.time(),
                "vram_est": cost_gb, "live_peak_gb": 0.0, "eval_ctrl": ctrl,
                "cur_bs": ctrl.cur_bs if ctrl else (var.micro_bs or None),
            },
        )
        if not job.cpu:
            last_launch_ts[dev] = time.monotonic()

    try:
        while pending or inflight or prewarming_by_card:
            # 0. Reap any prewarming child that exited BEFORE promotion (aborted cleanly or failed during CPU prep)
            for dev_pw, meta_pw in list(prewarming_by_card.items()):
                fut_pw: Future = meta_pw["fut"]
                if not fut_pw.done():
                    continue
                prewarming_by_card.pop(dev_pw, None)
                job_pw: Job = meta_pw["job"]
                try:
                    _nm, ok_pw, el_pw, lp_pw, _pid, rc_pw = fut_pw.result()
                except Exception as exc_pw:
                    ok_pw, el_pw, lp_pw, rc_pw = False, time.monotonic() - meta_pw["started"], "", 1
                    print(f"[vr-par] prewarm exception for {job_pw.name}: {exc_pw}", file=sys.stderr, flush=True)
                if meta_pw.get("ctrl") is not None:
                    meta_pw["ctrl"].cleanup()
                if meta_pw.get("hs_path") and os.path.exists(meta_pw["hs_path"]):
                    try:
                        os.remove(meta_pw["hs_path"])
                    except OSError:
                        pass
                cleanup_prewarm_files(meta_pw.get("gate_path"), meta_pw.get("ready_path"))
                if meta_pw.get("worker_tmpdir"):
                    shutil.rmtree(meta_pw["worker_tmpdir"], ignore_errors=True)
                if rc_pw == PREWARM_ABORT_EXIT_CODE or meta_pw.get("prewarm_aborted"):
                    _mark_pending_skipped(job_pw.name)
                elif ok_pw:
                    if job_pw.name in coalesce_res.groups_by_synth:
                        _expand_coalesced_outcome(job_pw, ok=True, elapsed_s=el_pw, log_path=lp_pw, rc=rc_pw)
                    else:
                        done_list.append((job_pw.name, round(el_pw, 3)))
                        done_set.add(job_pw.name)
                        if on_job_done:
                            on_job_done(job_pw.name, True, el_pw, rc_pw)
                else:
                    rsn_pw = f"prewarm_failed (rc={rc_pw})"
                    if job_pw.name in coalesce_res.groups_by_synth:
                        _expand_coalesced_outcome(job_pw, ok=False, elapsed_s=el_pw, log_path=lp_pw, rc=rc_pw, fail_reason=rsn_pw)
                    else:
                        fail_list.append((job_pw.name, rsn_pw))
                        fail_set.add(job_pw.name)
                        if on_job_done:
                            on_job_done(job_pw.name, False, el_pw, rc_pw)
                    _emit_failed_worker_log_tail(job_pw.name, lp_pw, rsn_pw, max_lines=failed_log_tail_lines)
                if running_cnt.get(dev_pw, 0) == 0:
                    lock_coord.release_card(dev_pw)

            # 1. Reap completed futures
            for fut in [f for f in list(inflight) if f.done()]:
                meta = inflight.pop(fut)
                job, var, dev, cost_gb = meta["job"], meta["variant"], meta["gpu"], meta["cost"]
                ctrl: EvalBatchController | None = meta["ctrl"]
                lanes_at_start: int = meta["lanes_at_start"]
                mon_rec = monitor.unregister_job(job.name) or {}

                if job.cpu:
                    running_cpu_jobs = max(0, running_cpu_jobs - 1)
                else:
                    acct_used[dev] = max(0.0, acct_used.get(dev, 0.0) - cost_gb)
                    running_cnt[dev] = max(0, running_cnt.get(dev, 0) - 1)
                    if running_cnt[dev] == 0:
                        running_models[dev].clear()
                        promoted = (
                            (dev in prewarming_by_card)
                            and (not nogo_applied_run)
                            and (not st.get("fail_fast_triggered"))
                            and (not st.get("deadline_stopped"))
                            and (not st.get("disk_full"))
                            and _promote_prewarm_job(dev)
                        )
                        if not promoted:
                            lock_coord.release_card(dev)
                if job.group:
                    running_groups[job.group] = max(0, running_groups.get(job.group, 0) - 1)

                try:
                    _nm, ok, elapsed_s, log_path, _pid, rc = fut.result()
                except Exception as exc:
                    ok, elapsed_s, log_path, rc = False, time.monotonic() - meta["started"], "", 1
                    print(f"[vr-par] runner exception for {job.name}: {exc}", file=sys.stderr, flush=True)

                sched_tel: dict[str, Any] | None = None
                if ctrl is not None:
                    hst_done = meta.get("hot_state")
                    sched_tel = {
                        "oom_count": ctrl.oom_count, "solo_ooms": ctrl.solo_ooms,
                        "upshifts": int(getattr(hst_done, "upshifts", 0) or 0),
                        "final_bs": ctrl.cur_bs, "oom_cap_bs": ctrl.oom_cap_bs,
                    }
                    if enable_warm_state and warm_state.enabled():
                        warm_state.record_eval_bs_state(
                            var.profile_key,
                            safe_bs=ctrl.proven_safe_bs if ok else None,
                            oom_cap_bs=(ctrl.oom_cap_bs if not ctrl.oom_was_contention else None),
                            oom_context=ctrl.export_oom_context() if ctrl.oom_count > 0 else None,
                            max_active_tokens=(ctrl.peak_active_tokens if (ok and ctrl.peak_active_tokens > 0 and ctrl.oom_count == 0) else None),
                            gpu_sig=gpu_sig, namespace=scale or "",
                        )
                    ctrl.cleanup()
                for fp_clean in (meta.get("hs_path"),):
                    if fp_clean and os.path.exists(fp_clean):
                        try:
                            os.remove(fp_clean)
                        except OSError:
                            pass
                cleanup_prewarm_files(meta.get("gate_path"), meta.get("ready_path"))
                if meta.get("worker_tmpdir"):
                    shutil.rmtree(meta["worker_tmpdir"], ignore_errors=True)
                watchdog.clear_worker(job.name)

                if not job.cpu:
                    tel_summary = build_job_telemetry_summary(
                        mon_rec, job_name=job.name, total_vram_gb=card_totals.get(dev, float(total_vram_gb)),
                        elapsed_s=elapsed_s, scheduler_stats=sched_tel,
                    )
                    if tel_summary is not None:
                        write_job_telemetry_summary(log_dir, job.name, tel_summary)

                if meta.get("gpu_preempted"):
                    st["gpu_preempts"] = int(st.get("gpu_preempts", 0)) + 1
                    if running_cnt.get(dev, 0) == 0:
                        lock_coord.preempting_cards.discard(dev)
                    retry_st.ready_after_ts[job.name] = time.monotonic() + 2.0
                    if job.name not in pending:
                        pending.insert(0, job.name)
                    continue

                if meta.get("nogo_cancelled"):
                    if job.name not in skipped_set:
                        skipped_set.add(job.name)
                        st["skipped"].append(job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, NOGO_EXIT_CODE)
                    continue

                if meta.get("fail_fast_cancelled"):
                    if job.name in coalesce_res.groups_by_synth:
                        for m_nm in coalesce_res.groups_by_synth[job.name].member_names:
                            if m_nm not in done_set and m_nm not in fail_set and m_nm not in skipped_set:
                                skipped_set.add(m_nm)
                                st["skipped"].append(m_nm)
                    elif job.name not in skipped_set:
                        skipped_set.add(job.name)
                        st["skipped"].append(job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, rc)
                    continue

                if rc == NOGO_EXIT_CODE:
                    sig_doc = read_nogo_signal(nogo_signal_path)
                    if sig_doc is None or (sig_doc.get("job") != job.name and str(sig_doc.get("scope") or "") != "run"):
                        tail_ng = _read_tail(log_path, max_bytes=4096)
                        ng_line = next((ln.strip() for ln in reversed(tail_ng.splitlines()) if "[NO-GO]" in ln), "")
                        sig_doc = {
                            "triggered": True, "scope": job.nogo_scope or "run", "group": job.group,
                            "job": job.name, "gate": "worker_nogo",
                            "reason": ng_line or f"worker {job.name} exited with NOGO_EXIT_CODE={NOGO_EXIT_CODE}",
                            "metrics": {}, "exit_code": NOGO_EXIT_CODE, "ts": time.time(),
                        }
                    _apply_nogo(sig_doc, source_job=job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, rc)
                    continue

                if rc == DEADLINE_EXIT_CODE:
                    st["deadline_stopped"] = True
                    skipped_set.add(job.name)
                    st["skipped"].append(job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, rc)
                    continue

                missing_done = _check_done_files(job.done, root) if (ok and job.done) else []
                if ok and missing_done:
                    ok, rc = False, 1

                if ok:
                    if job.name in coalesce_res.groups_by_synth:
                        _expand_coalesced_outcome(job, ok=True, elapsed_s=elapsed_s, log_path=log_path, rc=rc)
                    else:
                        done_list.append((job.name, round(elapsed_s, 3)))
                        done_set.add(job.name)
                    live_peak = float(mon_rec.get("live_peak_gb") or 0.0)
                    siblings = [(v.micro_bs, v.profile_key) for v in variants_by_job.get(job.name, ())]
                    if not job.cpu and live_peak > 0.2:
                        learn_peaks(prof, profile_key=var.profile_key, measured_peak_gb=live_peak, sibling_rungs=siblings, current_bs=var.micro_bs)
                        _save_vram_profile(profile_path, prof, scale)
                        if enable_warm_state and warm_state.enabled():
                            warm_state.record_vram_peak(var.profile_key, live_peak, gpu_sig=gpu_sig, namespace=scale or "")
                    if not job.cpu:
                        perf.record_task(
                            pprof, gpu=g_name, family=var.family, lanes=lanes_at_start, task_s=elapsed_s,
                            batch=var.micro_bs or None, peak_gb=live_peak if live_peak > 0 else None,
                            total_gb=card_totals.get(dev), run_id=run_id or None,
                        )
                    if job.name not in coalesce_res.groups_by_synth:
                        if on_job_done:
                            on_job_done(job.name, True, elapsed_s, rc)
                        verdict_doc: dict[str, Any] | None = None
                        if callable(job.nogo_gate):
                            verdict_doc = _normalize_nogo_verdict(
                                job.nogo_gate({"job": job.name, "group": job.group, "elapsed_s": elapsed_s, "log_path": log_path, "out": job.out, "done": list(job.done), "workdir": root, "stats": st}),
                                job=job,
                            )
                        if verdict_doc is None and callable(nogo_check):
                            verdict_doc = _normalize_nogo_verdict(nogo_check(job.name, True, rc, log_path, st), job=job)
                        if verdict_doc is not None:
                            signal_nogo(
                                verdict_doc["reason"], gate=verdict_doc["gate"], scope=verdict_doc["scope"],
                                group=verdict_doc["group"], job=verdict_doc["job"], metrics=verdict_doc.get("metrics"),
                                signal_path=nogo_signal_path, exit_process=False,
                            )
                            _apply_nogo(verdict_doc, source_job=job.name)
                    continue

                # Delegate failure classification & backoff to pure `JobRetryState`
                tail = _read_tail(log_path, max_bytes=32768)
                siblings = [(v.micro_bs, v.profile_key) for v in variants_by_job.get(job.name, ())]
                dec = retry_st.evaluate_failure(
                    job, var, rc=rc, cost_gb=cost_gb, lanes_at_start=lanes_at_start,
                    tail=tail, missing_done=missing_done, ctrl=ctrl, root=root,
                    variants_count=len(variants_by_job.get(job.name, ())),
                    oom_retries=oom_retries, retry_backoff_s=retry_backoff_s,
                    max_taint_recycles=max_taint_recycles, flash_evict_policy=flash_evict_policy,
                    fail_fast=eff_fail_fast,
                )
                if dec.stat_key:
                    st[dec.stat_key] = int(st.get(dec.stat_key, 0)) + 1
                if dec.learned_vram_gb is not None:
                    _drop_dead_profile(prof, var.profile_key, failed_bs=var.micro_bs, sibling_rungs=siblings)
                    prof[var.profile_key] = max(float(prof.get(var.profile_key, 0.0)), float(dec.learned_vram_gb))
                    _save_vram_profile(profile_path, prof, scale)
                    if enable_warm_state and warm_state.enabled():
                        warm_state.record_vram_peak(var.profile_key, float(dec.learned_vram_gb), gpu_sig=gpu_sig, namespace=scale or "")
                if dec.log_msg:
                    txt = runlog.paint(dec.log_msg, dec.log_color) if dec.log_color else dec.log_msg
                    print(txt, file=sys.stderr if dec.log_stderr else sys.stdout, flush=True)
                if dec.action == "requeue":
                    retry_st.ready_after_ts[job.name] = time.monotonic() + dec.backoff_s
                    pending.insert(0, job.name)
                elif dec.action == "abort_all":
                    if job.name in coalesce_res.groups_by_synth:
                        _expand_coalesced_outcome(
                            job, ok=False, elapsed_s=elapsed_s, log_path=log_path, rc=rc, fail_reason=dec.reason
                        )
                    else:
                        fail_list.append((job.name, dec.reason))
                        fail_set.add(job.name)
                        if on_job_done:
                            on_job_done(job.name, False, elapsed_s, rc)
                    _emit_failed_worker_log_tail(job.name, log_path, dec.reason, max_lines=failed_log_tail_lines)
                    st["fail_fast_triggered"] = True
                    if not st.get("fail_fast_reason"):
                        st["fail_fast_reason"] = dec.reason
                        st["fail_fast_job"] = job.name
                    _abort_all_prewarms()
                    n_pend_skip = len(pending)
                    for rem_nm in list(pending):
                        _mark_pending_skipped(rem_nm)
                    n_inf_cancel = 0
                    for m_inf in inflight.values():
                        if not m_inf.get("fail_fast_cancelled") and not m_inf.get("nogo_cancelled"):
                            m_inf["fail_fast_cancelled"] = True
                            m_inf["cancel_event"].set()
                            n_inf_cancel += 1
                    if n_pend_skip > 0 or n_inf_cancel > 0:
                        ff_msg = (
                            f"[vr-par][FAIL-FAST] Aborting remaining {n_pend_skip} pending / {n_inf_cancel} inflight "
                            f"job(s) after {job.name}: {dec.reason} (opt-out: --no-fail-fast / fail_fast='off')"
                        )
                        print(runlog.paint(ff_msg, "bold_red"), file=sys.stderr, flush=True)
                else:
                    if job.name in coalesce_res.groups_by_synth:
                        _expand_coalesced_outcome(
                            job, ok=False, elapsed_s=elapsed_s, log_path=log_path, rc=rc, fail_reason=dec.reason
                        )
                    else:
                        fail_list.append((job.name, dec.reason))
                        fail_set.add(job.name)
                        if on_job_done:
                            on_job_done(job.name, False, elapsed_s, rc)
                    _emit_failed_worker_log_tail(job.name, log_path, dec.reason, max_lines=failed_log_tail_lines)

            # 1b-2b. NO-GO poll, orphan pruning, zero-wiring model RAII eviction
            _poll_live_nogo()
            _prune_orphans()
            _reap_exhausted_models()

            # 3. Cooperative GPU preemption + Session deadline + Two-tier Disk guard
            lock_coord.check_incoming_preemptions(inflight)
            if pending and watchdog.deadline_reached():
                st["deadline_stopped"] = True
                _abort_all_prewarms()
                for nm in list(pending):
                    _mark_pending_skipped(nm)

            if pending:
                d_res = watchdog.check_disk(float(_disk_fn()))
                if d_res.warn_triggered:
                    print(runlog.paint(d_res.message, "orange_red"), file=sys.stderr, flush=True)
                    if disk_notify:
                        try:
                            notify.warn("disk low", detail=d_res.message)
                        except Exception:
                            pass
                if d_res.abort_triggered:
                    st["disk_full"] = True
                    _abort_all_prewarms()
                    if disk_notify:
                        try:
                            notify.send(f"{d_res.message}; aborting {len(pending)} pending jobs.", title="velarun disk full")
                        except Exception:
                            pass
                    for nm in list(pending):
                        _mark_pending_skipped(nm)

            # Single-fetch per-iteration telemetry helper
            iter_loaded = False
            iter_used: dict[int, float] = {}
            iter_util: dict[int, float] = {}
            iter_ram: float | None = None
            snap_fresh_s = max(float(sample_s), 1.5)

            def _ensure_iter_telemetry() -> tuple[dict[int, float], dict[int, float], float | None]:
                nonlocal iter_loaded, iter_used, iter_util, iter_ram
                if iter_loaded:
                    return iter_used, iter_util, iter_ram
                iter_loaded = True
                if sample_s > 0:
                    s_u, s_ut, s_r, s_age = monitor.snapshot()
                    if s_age <= snap_fresh_s:
                        iter_used, iter_util, iter_ram = s_u, s_ut, s_r
                        return iter_used, iter_util, iter_ram
                iter_used = _used_fn() if _used_fn is not None else {}
                iter_util = {}
                iter_ram = _ram_fn() if _ram_fn is not None else None
                return iter_used, iter_util, iter_ram

            # 5. Live hot-eval-bs upshift & telemetry sync
            if inflight and enable_hot_eval_bs:
                live_used, live_util, _ = _ensure_iter_telemetry()
                pend_shareable = [
                    float(by_name[n].vram_gb) for n in pending
                    if not by_name[n].cpu and not by_name[n].exclusive and edges.get(n, set()).issubset(done_set)
                ]
                min_shareable_peer_gb = min(pend_shareable) if pend_shareable else None
                active_snap = monitor.active_jobs()
                for meta in inflight.values():
                    ctrl, hst, dev = meta.get("ctrl"), meta.get("hot_state"), meta.get("gpu", -1)
                    if ctrl is None or hst is None or dev < 0:
                        continue
                    eff_mpc = int(max_per_card) if int(max_per_card) > 0 else 16
                    card_can_cosched = eff_mpc > running_cnt.get(dev, 1) and not bool(getattr(meta["job"], "exclusive", False))
                    mon_cur = active_snap.get(meta["name"]) or {}
                    live_proc_gb = float(mon_cur.get("live_cur_gb") or 0.0)
                    eff_proc_gb = live_proc_gb if live_proc_gb > 0.0 else (ctrl.torch_reserved_gb if ctrl.torch_reserved_gb > 0.0 else None)
                    unalloc_other = sum(
                        max(0.0, float(m2["cost"]) - float((active_snap.get(m2["name"]) or {}).get("live_cur_gb") or 0.0))
                        for m2 in inflight.values() if m2 is not meta and m2.get("gpu") == dev
                    )

                    def _on_hot_upshift(jname: str, old_bs: int, new_b: int, pred_gb: float, _m: dict[str, Any] = meta, _d: int = dev) -> None:
                        prev_c = float(_m["cost"])
                        next_c = max(prev_c, float(pred_gb))
                        if next_c > prev_c:
                            _m["cost"] = next_c
                            acct_used[_d] = acct_used.get(_d, 0.0) + (next_c - prev_c)
                        print(f"{runlog.paint('[vr-par]', 'bold_blue')} {jname}  {runlog.paint(f'B{old_bs} → B{new_b}', 'green')}  gpu{_d}", flush=True)

                    new_bs = manage_dyn_eval_bs(
                        ctrl, hst,
                        card_used_gb=float(live_used.get(dev, meta["cost"])),
                        card_total_gb=card_totals.get(dev, float(total_vram_gb)),
                        reserve_gb=eff_reserve,
                        budget_gb=budget_by_card.get(dev),
                        gpu_util_pct=live_util.get(dev),
                        running_on_card=running_cnt.get(dev, 1),
                        unalloc_other_gb=unalloc_other,
                        allow_multilane=allow_multilane_upshift,
                        pending_peer_min_vram_gb=min_shareable_peer_gb if card_can_cosched else None,
                        proc_vram_gb=eff_proc_gb,
                        on_upshift=_on_hot_upshift,
                    )
                    if new_bs is not None:
                        st["hot_upshifts"] += 1
                    _sync_ctrl_to_monitor(monitor, meta["name"], ctrl)

            # 5b. Unified Host-RAM & RSS-growth Watchdog (`ResourceWatchdog`)
            if inflight and (ram_warn_gb > 0 or ram_recycle_gb > 0 or ram_growth_alert_gb > 0):
                _, _, cur_avail_ram = _ensure_iter_telemetry()
                active_snap = monitor.active_jobs()
                samples = [
                    WorkerRamSample(
                        name=m_g["name"],
                        rss_gb=float((active_snap.get(m_g["name"]) or {}).get("live_rss_gb") or 0.0),
                        baseline_rss_gb=(active_snap.get(m_g["name"]) or {}).get("rss_baseline_gb"),
                        eligible_for_recycle=(not m_g.get("ram_recycle_requested")) and retry_st.taint_recycles.get(m_g["name"], 0) < max(0, int(max_taint_recycles)),
                    )
                    for m_g in inflight.values()
                ]
                r_res = watchdog.check_ram(cur_avail_ram, workers=samples)
                for _nm, msg in r_res.growth_alerts + r_res.warn_alerts:
                    print(runlog.paint(msg, "orange_red"), flush=True)
                if r_res.recycle_victim:
                    victim = next((m_g for m_g in inflight.values() if m_g["name"] == r_res.recycle_victim), None)
                    if victim is not None:
                        victim["ram_recycle_requested"] = True
                        print(runlog.paint(r_res.recycle_alert, "orange_red"), flush=True)
                        victim["ram_recycle_event"].set()

            # 6. Admit ready jobs
            now_m = time.monotonic()
            ready_names = [
                nm for nm in pending
                if edges.get(nm, set()).issubset(done_set)
                and now_m >= retry_st.ready_after_ts.get(nm, 0.0)
                and _wait_ready(by_name[nm].wait, root)
            ]

            if ready_names:
                # 6a. CPU jobs
                cpu_limit = max(1, int(cpu_cap)) if cpu_cap > 0 else max(2, gpu_profile.cpu_count() // 2)
                for nm in list(ready_names):
                    j = by_name[nm]
                    if not j.cpu or running_cpu_jobs >= cpu_limit:
                        continue
                    if j.group and j.group in g_caps and running_groups.get(j.group, 0) >= g_caps[j.group]:
                        continue
                    pending.remove(nm)
                    ready_names.remove(nm)
                    _submit_job(j, -1, variants_by_job[nm][0], 0.0)

                # 6b. GPU jobs
                gpu_ready = [nm for nm in ready_names if not by_name[nm].cpu]
                if gpu_ready:
                    live_used, _, avail_ram = _ensure_iter_telemetry()
                    ram_res = float(ram_reserve_gb) if float(ram_reserve_gb) > 0 else dynamic_ram_reserve_gb(avail_ram)
                    ram_rem = max(0.0, avail_ram - ram_res) if avail_ram is not None else None
                    cpu_rem = None
                    if cpu_probe:
                        l1, ncpu = gpu_mod.cpu_load()
                        cpu_rem = max(1.0, float(ncpu) - l1)

                    acct_rem = {g: max(0.0, budget_by_card[g] - acct_used.get(g, 0.0)) for g in card_ids}
                    free_rem = {g: (max(0.0, card_totals[g] - eff_reserve - float(live_used[g])) if g in live_used else acct_rem[g]) for g in card_ids}
                    slot_cap = {g: (max(0, int(max_per_card) - running_cnt.get(g, 0)) if max_per_card > 0 else max(1, 16 - running_cnt.get(g, 0))) for g in card_ids}
                    group_rem = {grp: max(0, cap - running_groups.get(grp, 0)) for grp, cap in g_caps.items()}

                    cands = build_gpu_candidates(
                        gpu_ready,
                        by_name=by_name, variants_by_job=variants_by_job,
                        banned_rungs=retry_st.banned_rungs, ranks=rk, max_rank=max_rk, plugin=plug,
                        vram_fn=lambda j, v, av: effective_variant_vram(
                            j, v, av, prof=prof, pprof=pprof, gpu_name=g_name, plugin=plug,
                            scale=scale, min_job_gb=min_job_gb, peak_margin=peak_margin,
                            min_vram_floor=retry_st.min_vram_floor,
                        ),
                    )
                    avail_cards, probed_locks, ext_blocked = lock_coord.acquire_available_cards(
                        card_ids, running_cnt=running_cnt, lead_label=gpu_ready[0], active_jobs=monitor.active_jobs(),
                    )
                    if not avail_cards:
                        lock_coord.handle_all_blocked(card_ids, ext_blocked, gpu_ready, pending, fail_list, fail_set, on_job_done)
                        admit_plan = []
                    else:
                        running_model_counts_by_card: dict[int, dict[str, int]] = {g: {} for g in card_ids}
                        for _m_inf in inflight.values():
                            _d_inf = int(_m_inf.get("gpu", -1))
                            _mk_inf = job_model_keys.get(_m_inf["name"])
                            if _d_inf >= 0 and _mk_inf:
                                _mc = running_model_counts_by_card.setdefault(_d_inf, {})
                                _mc[_mk_inf] = _mc.get(_mk_inf, 0) + 1
                        running_models_live = {g: set(mc) for g, mc in running_model_counts_by_card.items()}
                        admit_plan = plan_admit(
                            cands, cards=avail_cards, acct_rem_by_card=acct_rem, free_rem_by_card=free_rem,
                            slot_cap_by_card=slot_cap, running_cnt_by_card=running_cnt,
                            running_models_by_card=running_models_live,
                            running_model_counts_by_card=running_model_counts_by_card,
                            max_same_model_per_card=max_same_model_per_card,
                            card_total_gb=card_totals, cpu_rem=cpu_rem, ram_rem=ram_rem, group_rem=group_rem,
                            perf_profile=pprof, gpu_name=g_name, enable_rollout=enable_rollout, edges=rank_edges,
                        )
                        if not admit_plan and not inflight and cands and avail_cards:
                            top_c = max(cands, key=lambda c: c["prio_w"])
                            admit_plan = [(avail_cards[0], top_c, min(top_c["opts"], key=lambda o: o["cost"]))]

                    admit_by_dev: dict[int, list[tuple[str, float]]] = {}
                    for d_a, c_a, o_a in admit_plan:
                        if c_a["name"] in pending:
                            admit_by_dev.setdefault(d_a, []).append((c_a["name"], float(o_a["cost"])))
                    admitted_now = 0
                    for dev, cand, opt in admit_plan:
                        nm = cand["name"]
                        if nm not in pending:
                            continue
                        if start_gap_s > 0 and running_cnt.get(dev, 0) > 0 and (time.monotonic() - last_launch_ts.get(dev, 0.0)) < float(start_gap_s):
                            continue
                        j_obj, j_cost = by_name[nm], float(opt["cost"])
                        proc_vram_budget = compute_per_process_vram_budget(
                            nm, j_obj, j_cost, dev,
                            budget_by_card=budget_by_card, card_totals=card_totals, total_vram_gb=total_vram_gb,
                            max_per_card=max_per_card, inflight=inflight, admit_by_dev=admit_by_dev,
                        )
                        pending.remove(nm)
                        _submit_job(j_obj, dev, opt["variant"], j_cost, vram_budget_gb=proc_vram_budget)
                        admitted_now += 1
                    lock_coord.release_unused_probed(probed_locks, running_cnt)
                    if admitted_now > 0:
                        starve_since = None

                    # 6b-tail. Cross-Model Tail-Overlap Zero-VRAM Pre-Warm Barrier
                    if enable_tail_prewarm and runner is None and pending:
                        rem_pw_cands = [
                            c for c in cands
                            if c["name"] in pending and is_job_prewarm_capable(by_name[c["name"]])
                        ]
                        if rem_pw_cands:
                            rem_pw_cands.sort(key=lambda c: (-float(c["prio_w"]), str(c["name"])))
                            active_snap_pw = monitor.active_jobs()
                            for dev_pw in card_ids:
                                if not rem_pw_cands:
                                    break
                                if running_cnt.get(dev_pw, 0) <= 0 or dev_pw in prewarming_by_card:
                                    continue
                                card_recs = [
                                    rec for rec in active_snap_pw.values() if int(rec.get("gpu", -1)) == dev_pw
                                ]
                                if not is_card_in_tail(card_recs, tail_lead_s=prewarm_lead_s):
                                    continue
                                chosen_pw = None
                                for cand_pw in rem_pw_cands:
                                    j_pw = by_name[cand_pw["name"]]
                                    if j_pw.group and j_pw.group in g_caps and running_groups.get(j_pw.group, 0) >= g_caps[j_pw.group]:
                                        continue
                                    if ram_rem is not None and ram_rem < max(4.0, float(j_pw.host_ram_gb)):
                                        continue
                                    chosen_pw = cand_pw
                                    break
                                if chosen_pw is None:
                                    continue
                                rem_pw_cands.remove(chosen_pw)
                                nm_pw = chosen_pw["name"]
                                j_pw = by_name[nm_pw]
                                opt_pw = chosen_pw["opts"][0]
                                pending.remove(nm_pw)
                                _submit_job(j_pw, dev_pw, opt_pw["variant"], float(opt_pw["cost"]), prewarm_mode=True)
                                st["tail_prewarms"] = int(st.get("tail_prewarms", 0)) + 1
                                print(
                                    runlog.paint(
                                        f"[vr-par][PREWARM] gpu{dev_pw} tail -> CPU/IO prewarming '{nm_pw}' (0 VRAM)",
                                        "cyan",
                                    ),
                                    flush=True,
                                )

            # 6c. Deadlock / starvation escape
            if pending and not inflight and not ready_names:
                if starve_since is None:
                    starve_since = time.monotonic()
                elif starvation_timeout_s > 0 and (time.monotonic() - starve_since) >= float(starvation_timeout_s):
                    for nm in list(pending):
                        _mark_pending_skipped(nm)
                    print(f"[vr-par] starvation/orphan deadlock escape after {starvation_timeout_s:.0f}s; skipped {len(st['skipped'])} blocked job(s)", file=sys.stderr, flush=True)
            else:
                starve_since = None

            # 7. Periodic heartbeat log
            if heartbeat_s > 0 and (time.monotonic() - last_hb_log) >= heartbeat_s:
                hb_tick_n += 1
                pend_task_n = sum(
                    len(coalesce_res.groups_by_synth[nm].member_names) if nm in coalesce_res.groups_by_synth else 1
                    for nm in pending
                )
                print(
                    monitor.format_fill_line(
                        done_n=len(done_list), fail_n=len(fail_list), pending_n=pend_task_n,
                        total_vram_by_card=card_totals, hb_tick=hb_tick_n,
                    ),
                    flush=True,
                )
                last_hb_log = time.monotonic()

            # Promote any idle prewarmer if card emptied before promotion
            for dev_pw in list(prewarming_by_card.keys()):
                if running_cnt.get(dev_pw, 0) == 0 and not nogo_applied_run and not st.get("fail_fast_triggered") and not st.get("deadline_stopped") and not st.get("disk_full"):
                    _promote_prewarm_job(dev_pw)

            if pending or inflight or prewarming_by_card:
                wait_s = max(0.01, float(admit_retry_s))
                wait_futs = list(inflight) + [m["fut"] for m in prewarming_by_card.values()]
                if wait_futs:
                    futures_wait(wait_futs, timeout=wait_s, return_when=FIRST_COMPLETED)
                else:
                    time.sleep(wait_s)
    finally:
        _abort_all_prewarms()
        monitor.stop()
        pool.shutdown(wait=True)
        for _m_pw in list(prewarming_by_card.values()):
            cleanup_prewarm_files(_m_pw.get("gate_path"), _m_pw.get("ready_path"))
        lock_coord.cleanup_all()

    wall_s = round(time.monotonic() - t_batch0, 2)
    st["wall_s"] = wall_s
    _save_vram_profile(profile_path, prof, scale)
    if perf_path:
        perf.record_run(pprof, gpu=g_name, run_id=run_id or None, cards=len(card_ids), n_tasks=len(done_list), wall_s=wall_s, families=list(base_fam.values()))
        perf.save(pprof, perf_path)

    if write_failed_json:
        try:
            atomic_write_json(
                os.path.join(log_dir, ".failed.json"),
                {
                    "names": [nm for nm, _ in fail_list],
                    "reasons": {nm: rsn for nm, rsn in fail_list},
                    "skipped": list(st.get("skipped") or []),
                    "disk_full": bool(st.get("disk_full")),
                    "deadline_stopped": bool(st.get("deadline_stopped")),
                    "nogo_triggered": bool(st.get("nogo_triggered")),
                    "nogo": st.get("nogo"),
                    "nogo_jobs": list(st.get("nogo_jobs") or []),
                    "fail_fast_mode": str(st.get("fail_fast_mode") or ""),
                    "fail_fast_triggered": bool(st.get("fail_fast_triggered")),
                    "fail_fast_reason": str(st.get("fail_fast_reason") or ""),
                    "fail_fast_job": str(st.get("fail_fast_job") or ""),
                },
                indent=1,
            )
        except OSError:
            pass

    if enable_autoprof:
        try:
            from velarun.profiler.autoprof import summarize_run_profiles

            summarize_run_profiles(log_dir)
        except Exception as exc:
            print(f"[vr-par] autoprof summarize warning: {exc}", file=sys.stderr, flush=True)

    return done_list, fail_list


class Scheduler:
    """High-level object-oriented wrapper around `run_batch()`."""

    def __init__(
        self,
        *,
        workdir: str | None = None,
        state_dir: str | None = None,
        plugin: TaskPlugin | str | None = None,
        notifier: Any | None = None,
    ) -> None:
        self.workdir = os.path.abspath(workdir or os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
        self.state_dir = os.path.abspath(state_dir or os.environ.get("VR_STATE_DIR") or os.path.join(self.workdir, "logs", "runner"))
        self.plugin = load_plugin(plugin)
        self.notifier = notifier

    def run(self, manifest: Manifest | str, options: SchedOptions | None = None) -> RunResult:
        opts = options or SchedOptions()
        m = Manifest.parse(manifest, default_vram=self.plugin.default_vram_gb()) if isinstance(manifest, str) else manifest
        _tuples, attrs = m.as_tuples_and_attrs()

        run_id = opts.run_id or os.environ.get("VR_RUN_ID") or time.strftime("run-%Y%m%d-%H%M%S")
        log_dir = opts.log_dir or os.path.join(self.state_dir, run_id)
        prof_path = opts.profile_path or os.path.join(self.state_dir, "vram_profile.json") if (opts.persist_vram_profile or bool(opts.profile_path)) else ""
        perf_path = opts.perf_path or os.path.join(self.state_dir, "perf_profile.json") if (opts.persist_perf_profile or bool(opts.perf_path)) else ""

        detected = [] if opts.no_gpu_probe else gpus()
        if opts.total_vram_gb is not None:
            tot_vram = float(opts.total_vram_gb)
            g_name = detected[0][1] if detected else "GPU"
            g_ids = opts.gpu_override or ([idx for idx, _, _ in detected] if detected else [0])
        elif detected:
            tot_vram = min(t for _, _, t in detected)
            g_name = detected[0][1]
            g_ids = opts.gpu_override or [idx for idx, _, _ in detected]
        else:
            tot_vram = float(os.environ.get("VR_VRAM_GB") or 24.0)
            g_name = "CPU"
            g_ids = opts.gpu_override or [0]

        if not opts.dry_run and not opts.no_gpu_probe and detected and any(not j.cpu for j in m.jobs):
            from velarun.host.detector import is_colab

            if is_colab():
                from velarun.host.colab_runner import check_min_gpu_spec

                check_min_gpu_spec(query_smi=True)

        if opts.dry_run:
            orig_edges_dr = build_edges(m.jobs, attrs, plugin=self.plugin)
            c_dr = (
                coalesce_resident_jobs(m.jobs, edges=orig_edges_dr, log_dir=log_dir, root=self.workdir, plugin=self.plugin, write_specs=False)
                if opts.coalesce_resident
                else CoalesceResult(jobs=list(m.jobs), edges=orig_edges_dr, rank_edges=orig_edges_dr)
            )
            fams = {j.name: self.plugin.shape_key(j.cmd, self.plugin.profile_namespace()) for j in c_dr.jobs}
            pprof = perf.load(perf_path) if perf_path else perf.new_profile()
            est = estimates_s(c_dr.jobs, pprof, g_name, fams)
            costs = {j.name: (0.0 if j.cpu else j.vram_gb) for j in c_dr.jobs}
            dr_attrs = {j.name: j.to_attr_dict() for j in c_dr.jobs}
            span, place = make_span(c_dr.jobs, c_dr.rank_edges, est, costs, g_ids, tot_vram, attrs=dr_attrs, max_per_card=opts.max_per_card)
            return RunResult(
                done=[], fails=[], skipped=[], wall_s=0.0, rc=0,
                stats={
                    "dry_run": True,
                    "estimated_makespan_s": span,
                    "placement": place,
                    "resident_coalesced_waves": c_dr.coalesced_wave_count,
                    "resident_coalesced_members": c_dr.coalesced_member_count,
                    "duplicate_cli_model_groups": c_dr.duplicate_cli_groups,
                },
            )

        st: dict[str, Any] = {}
        done, fails = run_batch(
            m.jobs, tot_vram, log_dir, opts.timeout_s,
            stats=st, free_probe=None if opts.no_gpu_probe else gpu_used,
            cpu_probe=not opts.no_cpu_probe, ram_probe=(lambda: None) if opts.no_ram_probe else None,
            disk_warn_gb=opts.disk_warn_gb, disk_abort_gb=opts.disk_abort_gb, disk_notify=not opts.no_disk_notify,
            budget_ratio=opts.budget_ratio, reserve_gb=opts.reserve_gb, ram_reserve_gb=opts.ram_reserve_gb,
            ram_warn_gb=opts.ram_warn_gb, ram_recycle_gb=opts.ram_recycle_gb,
            task_offset=opts.task_offset, task_total=opts.task_total,
            ram_growth_alert_gb=opts.ram_growth_alert_gb, isolate_worker_tmpdir=opts.isolate_worker_tmpdir,
            max_taint_recycles=opts.max_taint_recycles, min_job_gb=opts.min_job_gb, peak_margin=opts.peak_margin,
            max_per_card=opts.max_per_card, max_same_model_per_card=opts.max_same_model_per_card,
            coalesce_resident=opts.coalesce_resident, enable_tail_prewarm=opts.enable_tail_prewarm,
            prewarm_lead_s=opts.prewarm_lead_s, oom_retries=opts.oom_retries, retry_backoff_s=opts.retry_backoff_s,
            admit_retry_s=opts.admit_retry_s, sample_s=opts.sample_s, heartbeat_s=opts.heartbeat_s,
            step_timeout_s=opts.step_timeout_s, eta_overrun_ratio=opts.eta_overrun_ratio,
            profile_path=prof_path, perf_path=perf_path, attrs=attrs, group_caps=opts.group_caps,
            gpu_ids=g_ids, gpu_name=g_name, cpu_cap=opts.cpu_cap, workdir=self.workdir,
            plugin=self.plugin, run_id=run_id, enable_hot_eval_bs=opts.enable_hot_eval_bs,
            enable_autoprof=opts.enable_autoprof, enable_warm_state=opts.enable_warm_state,
            flash_evict_policy=opts.flash_evict_policy, fail_fast=opts.fail_fast, start_gap_s=opts.start_gap_s,
            starvation_timeout_s=opts.starvation_timeout_s, max_eval_bs=opts.max_eval_bs,
            allow_multilane_upshift=opts.allow_multilane_upshift, enable_rollout=opts.enable_rollout,
            write_failed_json=opts.write_failed_json, exclusive_gpu_lock=opts.exclusive_gpu_lock,
            gpu_lock_timeout_s=opts.gpu_lock_timeout_s, preempt_gpu_lock=opts.preempt_gpu_lock,
            allow_preempt_gpu_lock=opts.allow_preempt_gpu_lock, offline_if_cached=opts.offline_if_cached,
            auto_evict_hf_models=opts.auto_evict_hf_models,
            failed_log_tail_lines=opts.failed_log_tail_lines,
            nogo_check=opts.nogo_check,
        )
        rc = DEADLINE_EXIT_CODE if st.get("deadline_stopped") else (NOGO_EXIT_CODE if st.get("nogo_triggered") else (3 if st.get("disk_full") else (1 if fails else 0)))
        return RunResult(
            done=done, fails=fails, skipped=list(st.get("skipped") or []),
            disk_full=bool(st.get("disk_full")), deadline_stopped=bool(st.get("deadline_stopped")),
            nogo_triggered=bool(st.get("nogo_triggered")), nogo=st.get("nogo"),
            nogo_jobs=list(st.get("nogo_jobs") or []),
            fail_fast_triggered=bool(st.get("fail_fast_triggered")),
            fail_fast_reason=str(st.get("fail_fast_reason") or ""),
            fail_fast_job=str(st.get("fail_fast_job") or ""),
            wall_s=float(st.get("wall_s") or 0.0), rc=rc, stats=st,
        )


def _parse_group_caps(raw: list[str]) -> dict[str, int]:
    caps: dict[str, int] = {}
    for item in raw:
        for tok in str(item).split(","):
            tok = tok.strip()
            if "=" not in tok:
                continue
            k, _, v = tok.partition("=")
            try:
                caps[k.strip()] = max(1, int(v.strip()))
            except ValueError:
                pass
    return caps


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Resource-aware multi-GPU DAG batch scheduler (vr-par)")
    ap.add_argument("manifest", help="Path to TSV manifest file")
    ap.add_argument("--workdir", default=os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
    ap.add_argument("--state-dir", default=os.environ.get("VR_STATE_DIR") or None)
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--plugin", default=os.environ.get("VR_SCHED_PLUGIN") or None, help="TaskPlugin spec 'mod:Attr'")
    ap.add_argument("--run-id", default=os.environ.get("VR_RUN_ID") or "")
    ap.add_argument("--timeout", type=float, default=14400.0, help="Per-job timeout in seconds")
    ap.add_argument("--step-timeout", type=float, default=0.0, help="Idle/heartbeat timeout in seconds (0=off)")
    ap.add_argument("--eta-overrun-ratio", type=float, default=0.0, help="Abort job if ETA > timeout * ratio (0=off)")
    ap.add_argument("--budget-ratio", type=float, default=0.96)
    ap.add_argument("--reserve-gb", type=float, default=0.0)
    ap.add_argument("--ram-reserve-gb", type=float, default=0.0)
    ap.add_argument("--max-per-card", type=int, default=0)
    ap.add_argument("--max-same-model-per-card", type=int, default=2, help="Max concurrent same-model black-box processes per card (0=unlimited)")
    ap.add_argument("--no-tail-prewarm", action="store_true", help="Disable zero-VRAM tail-overlap prewarming for next model")
    ap.add_argument("--prewarm-lead-s", type=float, default=60.0, help="Tail ETA window (s) to trigger next-model CPU/IO prewarm")
    ap.add_argument("--cpu-cap", type=int, default=0)
    ap.add_argument("--group-cap", action="append", default=[], help="Group cap 'name=N' (repeatable)")
    ap.add_argument("--oom-retries", type=int, default=2)
    ap.add_argument("--disk-warn-gb", type=float, default=4.0)
    ap.add_argument("--disk-abort-gb", type=float, default=1.5)
    ap.add_argument("--vram-gb", type=float, default=None, help="Override total VRAM per GPU (GiB)")
    ap.add_argument("--devices", default="", help="Comma-separated GPU device indices (e.g. '0,1')")
    ap.add_argument("--flash-evict-policy", choices=("retry_solo", "abort"), default="retry_solo")
    ff_grp = ap.add_mutually_exclusive_group()
    ff_grp.add_argument(
        "--fail-fast-deterministic",
        dest="fail_fast",
        action="store_const",
        const="deterministic",
        help="Abort remaining pending/inflight jobs on deterministic Python code/import/bypass errors (DEFAULT)",
    )
    ff_grp.add_argument(
        "--fail-fast",
        dest="fail_fast",
        action="store_const",
        const="all",
        help="Abort remaining pending/inflight jobs on ANY permanent job failure",
    )
    ff_grp.add_argument(
        "--no-fail-fast",
        "--keep-going",
        dest="fail_fast",
        action="store_const",
        const="off",
        help="Disable global fail-fast; continue independent jobs even after deterministic code errors",
    )
    ap.set_defaults(fail_fast=None)
    ap.add_argument("--max-eval-bs", type=int, default=0, help="Explicit cap on dynamic eval batch size (0=uncapped)")
    ap.add_argument("--start-gap", type=float, default=0.0, help="Stagger seconds between launches on same GPU")
    ap.add_argument("--allow-multilane-upshift", action="store_true")
    ap.add_argument("--no-rollout", action="store_true")
    ap.add_argument("--no-gpu-probe", action="store_true")
    ap.add_argument("--no-cpu-probe", action="store_true")
    ap.add_argument("--no-ram-probe", action="store_true")
    ap.add_argument("--no-hot-eval-bs", action="store_true")
    ap.add_argument("--persist-vram-profile", action="store_true")
    ap.add_argument("--persist-perf-profile", action="store_true")
    ap.add_argument("--warm-state", action="store_true")
    ap.add_argument("--no-warm-state", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--autoprof", action="store_true")
    ap.add_argument("--preempt", action="store_true")
    ap.add_argument("--no-allow-preempt", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sched = Scheduler(workdir=args.workdir, state_dir=args.state_dir, plugin=args.plugin)
    gpu_ov = [int(x.strip()) for x in str(args.devices).split(",") if x.strip()] if str(args.devices or "").strip() else None
    opts = SchedOptions(
        log_dir=args.log_dir, timeout_s=args.timeout, step_timeout_s=args.step_timeout,
        eta_overrun_ratio=args.eta_overrun_ratio, budget_ratio=args.budget_ratio,
        reserve_gb=args.reserve_gb, ram_reserve_gb=args.ram_reserve_gb, max_per_card=args.max_per_card,
        max_same_model_per_card=args.max_same_model_per_card,
        enable_tail_prewarm=not args.no_tail_prewarm, prewarm_lead_s=args.prewarm_lead_s,
        cpu_cap=args.cpu_cap, group_caps=_parse_group_caps(args.group_cap), oom_retries=args.oom_retries,
        disk_warn_gb=args.disk_warn_gb, disk_abort_gb=args.disk_abort_gb, total_vram_gb=args.vram_gb,
        gpu_override=gpu_ov, flash_evict_policy=args.flash_evict_policy, fail_fast=args.fail_fast, max_eval_bs=args.max_eval_bs,
        start_gap_s=args.start_gap, allow_multilane_upshift=args.allow_multilane_upshift,
        enable_rollout=not args.no_rollout, no_gpu_probe=args.no_gpu_probe, no_cpu_probe=args.no_cpu_probe,
        no_ram_probe=args.no_ram_probe, enable_hot_eval_bs=not args.no_hot_eval_bs,
        enable_autoprof=args.autoprof or (os.environ.get("VR_AUTOPROF", "0") == "1"),
        enable_warm_state=bool(args.warm_state) and not bool(args.no_warm_state),
        persist_vram_profile=bool(args.persist_vram_profile), persist_perf_profile=bool(args.persist_perf_profile),
        run_id=args.run_id, preempt_gpu_lock=(True if args.preempt else None),
        allow_preempt_gpu_lock=(False if args.no_allow_preempt else None), dry_run=args.dry_run,
    )
    res = sched.run(args.manifest, opts)
    if args.dry_run:
        print(json.dumps(res.stats, ensure_ascii=False, indent=2))
        return 0
    tag_s = runlog.paint("[vr-par]", "bold_blue")
    fail_seg = f" {runlog.paint(f'fail={len(res.fails)}', 'bold_red')}" if res.fails else ""
    print(f"{tag_s} finished: done={len(res.done)}{fail_seg} skipped={len(res.skipped)} wall={res.wall_s:.1f}s rc={res.rc}", flush=True)
    return res.rc


__all__ = [
    "AdaptiveTaskPlugin",
    "BatchPolicyState",
    "DEADLINE_EXIT_CODE",
    "DefaultTaskPlugin",
    "EvalBatchController",
    "EvalBatchPlugin",
    "FLASH_EVICT_EXIT_CODE",
    "FlexBatchPlugin",
    "HotEvalState",
    "OOM_PAT",
    "RunResult",
    "SchedOptions",
    "Scheduler",
    "TaskPlugin",
    "_solve_card_pack",
    "build_edges",
    "estimates_s",
    "gpu_total",
    "gpu_used",
    "gpus",
    "host_avail_ram_gb",
    "is_model_load_oom_log",
    "is_oom_log",
    "make_span",
    "parse_oom_gb",
    "plan_admit",
    "ranks_s",
    "run_batch",
    "run_one",
    "task_env",
]

if __name__ == "__main__":
    raise SystemExit(main())
