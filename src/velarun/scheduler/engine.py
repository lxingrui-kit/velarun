#!/usr/bin/env python3
"""Resource-aware multi-GPU DAG batch scheduler (`vr-par`) — v2 modular engine.

Coordinates:
  - Manifest DAG dependencies (`after=`, `wait=`, `out=`) & critical-path ranking (`planner`)
  - Multi-dimensional vector bin-packing across VRAM, Host RAM (cgroup v1/v2), CPU,
    `exclusive=1` cards, `mpc=` caps, `group_caps`, and model co-residency affinity
  - Adaptive micro-batch (`FlexBatchPlugin`) & eval batch (`EvalBatchPlugin`) rungs
  - Single-controller live hot-eval-bs upshifting (`hot_ctrl`)
  - OOM learning, reverse-monotonic profile healing, `rc=137` Host-RAM step-down,
    `rc=86` FlashAttention eviction solo retry, `rc=85` session deadline graceful drain,
    `step_timeout_s`, and `EtaOverrunGuard`
  - Ephemeral warm-state persistence (`host.warm_state`) & zero-touch `profiler.autoprof`
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass, field
import json
import math
import os
import re
import secrets
import shutil
import sys
import threading
import time
from typing import Any, Callable

from velarun.host import gpu_lock as gpu_lock_mod
from velarun.host import gpu_profile, warm_state
from velarun.logging import runlog
from velarun.notify import feishu as notify
from velarun.scheduler import gpu as gpu_mod
from velarun.scheduler import perf
from velarun.scheduler.budget import DEADLINE_EXIT_CODE, should_stop_for_deadline
from velarun.scheduler.gpu import (
    FLASH_EVICT_EXIT_CODE,
    NOGO_EXIT_CODE,
    OOM_PAT,
    RAM_PRESSURE_RECYCLE_EXIT_CODE,
    TAINTED_RECYCLE_EXIT_CODE,
    EvalBatchController,
    dynamic_ram_reserve_gb,
    dynamic_vram_reserve_gb,
    gpu_total,
    gpu_used,
    gpus,
    host_avail_ram_gb,
    is_deterministic_nonretryable_log,
    is_model_load_oom_log,
    is_oom_log,
    is_resident_isolated_failure_log,
    parse_oom_gb,
    run_one,
    task_env,
)
from velarun.scheduler.hot_ctrl import HotEvalState, manage_dyn_eval_bs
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
from velarun.worker.io import atomic_write_json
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
    flash_evict_policy: str = "retry_solo"  # "retry_solo" | "abort"
    start_gap_s: float = 0.0
    starvation_timeout_s: float = 600.0
    max_eval_bs: int = 0  # 0 = uncapped
    allow_multilane_upshift: bool = False
    enable_rollout: bool = True
    write_failed_json: bool = True
    exclusive_gpu_lock: bool | None = None
    gpu_lock_timeout_s: float | None = None
    preempt_gpu_lock: bool | None = None
    allow_preempt_gpu_lock: bool | None = None
    offline_if_cached: bool = False
    auto_evict_hf_models: str = "auto"  # "auto" (cloud-only RAII) | "always" | "off"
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
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        doc: dict[str, Any] = dict(sorted(profile.items()))
        if namespace:
            doc["_scale"] = str(namespace)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except OSError:
        pass


def _drop_dead_profile(
    profile: dict[str, float],
    failed_pkey: str,
    *,
    failed_bs: int = 0,
    sibling_rungs: list[tuple[int, str]] | None = None,
) -> None:
    """Invalidate a failed profile key without corrupting higher flex/eval rungs."""
    profile.pop(failed_pkey, None)
    if sibling_rungs and failed_bs > 0:
        # Higher rungs remain valid (or stricter); only drop equal/smaller rungs that were clearly under-estimated
        for bs_other, pkey_other in sibling_rungs:
            if bs_other == failed_bs:
                profile.pop(pkey_other, None)


def _check_done_files(done_paths: list[str], workdir: str) -> list[str]:
    missing: list[str] = []
    for rel in done_paths:
        p = rel if os.path.isabs(rel) else os.path.join(workdir, rel)
        try:
            if not os.path.exists(p):
                missing.append(rel)
            elif os.path.isfile(p) and os.path.getsize(p) <= 0:
                missing.append(rel)
        except OSError:
            missing.append(rel)
    return missing


def _wait_ready(wait_paths: list[str], workdir: str) -> bool:
    for rel in wait_paths:
        p = rel if os.path.isabs(rel) else os.path.join(workdir, rel)
        if not os.path.exists(p):
            return False
    return True


def _normalize_jobs(
    jobs: list[tuple[str, float, str] | Job],
    attrs: dict[str, dict[str, Any]] | None,
) -> list[Job]:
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

        mpc_val = None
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
    st.setdefault("skipped", [])
    st.setdefault("disk_full", False)
    st.setdefault("deadline_stopped", False)
    st.setdefault("nogo_triggered", False)
    st.setdefault("nogo", None)
    st.setdefault("nogo_jobs", [])
    st.setdefault("nogo_groups", [])
    st.setdefault("oom_events", 0)
    st.setdefault("hot_upshifts", 0)
    st.setdefault("taint_recycles", 0)
    st.setdefault("ram_recycles", 0)
    st.setdefault("gpu_preempts", 0)
    st.setdefault("evicted_hf_models", [])

    nogo_signal_path = os.path.join(log_dir, ".vr_nogo.json")
    nogo_verdict_path = os.path.join(log_dir, "nogo_verdict.json")
    for stale_nogo in (nogo_signal_path, nogo_verdict_path):
        if os.path.isfile(stale_nogo):
            try:
                os.remove(stale_nogo)
            except OSError:
                pass

    job_list = _normalize_jobs(jobs, attrs)
    # Remove stale per-job log / telemetry artifacts from prior runs sharing `log_dir`
    # so live log tailers and AutoProf never replay old failures or mix prior runs.
    for j in job_list:
        for stale_name in (
            f"{j.name}.log",
            f"{j.name}.prof.json",
            f"{j.name}_gpu_telemetry_summary.json",
        ):
            stale_p = os.path.join(log_dir, stale_name)
            if os.path.isfile(stale_p):
                try:
                    os.remove(stale_p)
                except OSError:
                    pass
    by_name: dict[str, Job] = {j.name: j for j in job_list}
    attrs_map = {j.name: j.to_attr_dict() for j in job_list}
    edges = build_edges(job_list, attrs_map, plugin=plug)

    scale = plug.profile_namespace()
    prof = profile if profile is not None else _load_vram_profile(profile_path, scale)
    pprof = perf_profile if perf_profile is not None else (perf.load(perf_path) if perf_path else perf.new_profile())

    # Discover GPUs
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

    eff_reserve = (
        float(reserve_gb)
        if float(reserve_gb) > 0
        else dynamic_vram_reserve_gb(min(card_totals.values()), platform_floor=True)
    )
    budget_by_card = {
        g: max(1.0, min(tot * float(budget_ratio), tot - eff_reserve))
        for g, tot in card_totals.items()
    }

    # Restore ephemeral warm state peaks & eval_bs caps if enabled
    gpu_sig = f"{g_name}:{int(min(card_totals.values()))}G"
    warm_eval_safe: dict[str, int] = {}
    warm_oom_caps: dict[str, int] = {}
    warm_oom_ctx: dict[str, dict[str, Any]] = {}
    warm_max_tokens: dict[str, int] = {}
    if enable_warm_state and warm_state.enabled():
        wdoc = warm_state.load_warm_state(gpu_sig=gpu_sig, namespace=scale or "")
        for k, v in (wdoc.get("vram_peaks") or {}).items():
            try:
                fv = float(v)
                if fv > float(prof.get(k, 0.0)):
                    prof[k] = fv
            except (TypeError, ValueError):
                pass
        warm_eval_safe = {str(k): int(v) for k, v in (wdoc.get("eval_bs_safe") or {}).items() if int(v or 0) > 0}
        warm_oom_caps = {str(k): int(v) for k, v in (wdoc.get("oom_caps") or {}).items() if int(v or 0) > 0}
        warm_max_tokens = {str(k): int(v) for k, v in (wdoc.get("max_active_tokens") or {}).items() if int(v or 0) > 0}
        warm_oom_ctx = {
            str(k): dict(v) for k, v in (wdoc.get("oom_context") or {}).items() if isinstance(v, dict)
        }

    # Pre-compute variants, families, ranks (0.0s pre-launch EvalBatchPlugin handshake validation!)
    if runner is None:
        from velarun.worker.batch_client import VelarunBypassError

        for j in job_list:
            if j.cpu or j.fixed_batch:
                continue
            has_eval_flag = EvalBatchPlugin.parse_eval_bs(j.cmd) is not None
            matches_eval_sc = bool(
                hasattr(plug, "matches_eval_script") and plug.matches_eval_script(j.cmd)
            )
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
                        "but `enable_hot_eval_bs=False`! Disabling live hot eval batch upshift is FORBIDDEN "
                        "in VelaRun strict mode."
                    )
                if not (hasattr(plug, "is_hot_eval_bs") and bool(plug.is_hot_eval_bs(j.cmd, attrs_map.get(j.name)))):
                    raise VelarunBypassError(
                        f"GPU eval job {j.name!r} carries --batch-size/--eval-bs (or matches eval_scripts) "
                        f"but Scheduler plugin `{type(plug).__name__}` does not enable hot eval upshift! "
                        "Pass `plugin=EvalBatchPlugin()` or `plugin=AdaptiveTaskPlugin()`."
                    )

    variants_by_job: dict[str, list[Variant]] = {}
    base_fam: dict[str, str] = {}
    for j in job_list:
        vlist = list(plug.variants(j, scale))
        lock = plug.resume_lock(j, root)
        if lock is not None:
            lm, la, _ep, _st = lock
            locked = [v for v in vlist if v.micro_bs == lm and v.grad_accum == la]
            if locked:
                vlist = locked
        variants_by_job[j.name] = vlist
        base_fam[j.name] = vlist[0].family if vlist else plug.shape_key(j.cmd, scale)

    est = estimates_s(job_list, pprof, g_name, base_fam)
    rk = ranks_s(edges, est)
    max_rk = max(rk.values(), default=1.0) or 1.0

    # Disk / RAM / CPU probes
    _disk_fn = disk_probe if disk_probe is not None else (lambda: gpu_mod.disk_avail_gb(root))
    _ram_fn = ram_probe if ram_probe is not None else (host_avail_ram_gb if os.name == "posix" else (lambda: None))
    _used_fn = free_probe if free_probe is not None else None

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
        task_total=int(task_total),
    )
    monitor.start()
    disk_warned = False
    last_launch_ts: dict[int, float] = {}
    starve_since: float | None = None

    pending: list[str] = [j.name for j in job_list]
    done_list: list[tuple[str, float]] = []
    done_set: set[str] = set()
    fail_list: list[tuple[str, str]] = []
    fail_set: set[str] = set()
    skipped_set: set[str] = set()

    # Per-job retry & rung tracking
    oom_attempts: dict[str, int] = {}
    err_attempts: dict[str, int] = {}
    evict_attempts: dict[str, int] = {}
    taint_recycles: dict[str, int] = {}
    ram_zero_progress_recycles: dict[str, int] = {}
    ram_last_progress_sig: dict[str, tuple[int, int]] = {}
    min_vram_floor: dict[str, float] = {}
    banned_rungs: dict[str, set[int]] = {}
    ready_after_ts: dict[str, float] = {}
    ram_warned_jobs: set[str] = set()
    ram_growth_alerted_jobs: set[str] = set()
    low_ram_streak: int = 0
    last_low_ram_ts: float = 0.0

    # Native Zero-Wiring Model Disk RAII: track per-job model_key references across the DAG.
    # In cloud mode (`auto_evict_hf_models="auto"` and `not is_local()`), the moment the LAST
    # pending/inflight job referencing a model finishes, its full HF `models--*` cache (incl. `blobs/`)
    # is evicted immediately without any per-project `AsyncAssetPool` boilerplate.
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
        mk_j = plug.model_key(j.cmd) if hasattr(plug, "model_key") else None
        if not mk_j:
            raw_attr_m = str(j.attrs.get("model") or j.attrs.get("model_id") or "").strip()
            if raw_attr_m:
                cleaned_m = raw_attr_m.rstrip("/\\").replace("\\", "/")
                parts_m = [p for p in cleaned_m.split("/") if p]
                mk_j = "/".join(parts_m[-2:]).lower() if len(parts_m) >= 2 else parts_m[0].lower()
        if mk_j:
            job_model_keys[j.name] = mk_j
    launched_models: set[str] = set()
    evicted_models: set[str] = set()

    def _reap_exhausted_models() -> None:
        if not eff_auto_evict_models or not launched_models:
            return
        still_needed: set[str] = set()
        for nm in pending:
            mk_p = job_model_keys.get(nm)
            if mk_p:
                still_needed.add(mk_p)
        for m_inf in inflight.values():
            mk_i = job_model_keys.get(m_inf["name"])
            if mk_i:
                still_needed.add(mk_i)
        dead_models = sorted(launched_models - still_needed - evicted_models)
        if not dead_models:
            return
        from velarun.models.download import evict_hf_model_cache

        allow_loc = evict_mode in ("always", "1", "true", "yes", "on")
        for mk_dead in dead_models:
            evicted_models.add(mk_dead)
            try:
                removed_dirs = evict_hf_model_cache(
                    mk_dead,
                    allow_local=allow_loc,
                    tag="[vr-par][model-raii]",
                )
                if removed_dirs:
                    st["evicted_hf_models"].extend(removed_dirs)
            except Exception:
                pass

    # Active futures
    # fut -> {name, gpu, variant, cost, started, ctrl, hot_state, lanes_at_start}
    inflight: dict[Future, dict[str, Any]] = {}
    acct_used: dict[int, float] = {g: 0.0 for g in card_ids}
    running_cnt: dict[int, int] = {g: 0 for g in card_ids}
    running_models: dict[int, set[str]] = {g: set() for g in card_ids}
    running_groups: dict[str, int] = {}
    running_cpu_jobs = 0

    g_caps = dict(group_caps or {})
    max_workers = max(4, len(card_ids) * 6 + max(2, cpu_cap or 4))
    pool = ThreadPoolExecutor(max_workers=max_workers)
    last_hb_log = time.monotonic()
    hb_tick_n = 0

    eff_exclusive_lock = (
        bool(exclusive_gpu_lock)
        if exclusive_gpu_lock is not None
        else (runner is None)
    ) and (not gpu_lock_mod.gpu_lock_disabled())
    eff_lock_timeout_s = gpu_lock_mod.default_gpu_lock_wait_sec(gpu_lock_timeout_s)
    eff_preempt_lock = gpu_lock_mod.default_gpu_lock_preempt(preempt_gpu_lock)
    eff_allow_preempt_lock = gpu_lock_mod.default_gpu_lock_allow_preempt(allow_preempt_gpu_lock)
    held_gpu_locks: dict[int, str] = {}
    preempting_cards: set[int] = set()
    preempt_sent_for_card: dict[int, int] = {}
    protected_logged_card: dict[int, int] = {}
    ext_lock_wait_since: float | None = None
    ext_lock_last_log: float = -1e9

    def _detect_foreign_cuda_proc(card_g: int) -> tuple[int, float] | None:
        if not eff_exclusive_lock:
            return None
        try:
            apps = gpu_mod.smi_apps() or {}
        except Exception:
            return None
        if not apps:
            return None
        own_pids: set[int] = {os.getpid()}
        own_sids: set[int] = set()
        for rec_a in monitor.active_jobs().values():
            p_i = int(rec_a.get("pid") or 0)
            s_i = int(rec_a.get("sid") or 0)
            if p_i > 0:
                own_pids.add(p_i)
            if s_i > 0:
                own_sids.add(s_i)
        worst: tuple[int, float] | None = None
        for fpid, (fg, fvram) in apps.items():
            if int(fg) != int(card_g) or float(fvram) < 0.5:
                continue
            if int(fpid) in own_pids:
                continue
            if own_sids and os.name == "posix":
                fsid = gpu_mod.sid_of(int(fpid))
                if fsid is not None and int(fsid) in own_sids:
                    continue
            if worst is None or float(fvram) > worst[1]:
                worst = (int(fpid), float(fvram))
        return worst

    def _effective_variant_vram(job: Job, v: Variant, all_v: list[Variant]) -> float:
        if job.cpu:
            return 0.0
        # 1. Direct profile hit
        if v.profile_key in prof:
            base = float(prof[v.profile_key])
        else:
            # 2. Interpolate from another profiled rung of this job
            anchor = next((o for o in all_v if o.profile_key in prof and o.micro_bs > 0), None)
            if anchor is not None and v.micro_bs > 0:
                base = plug.estimate_rung_vram(
                    v.micro_bs,
                    anchor_m=anchor.micro_bs,
                    anchor_gb=float(prof[anchor.profile_key]),
                    scale=scale,
                    min_gb=min_job_gb,
                )
            else:
                # 3. Perf profile family peak or declared manifest VRAM
                pf_gb = perf.per_task_gb(pprof, g_name, v.family)
                base = float(pf_gb) if (pf_gb and pf_gb > 0) else float(v.vram_gb)
                if hasattr(plug, "unprofiled_vram_floor"):
                    base = max(base, float(plug.unprofiled_vram_floor(v.cmd, scale, v.micro_bs or 1, base)))
        floored = max(base * float(peak_margin), min_vram_floor.get(job.name, 0.0), float(min_job_gb))
        return round(floored, 2)

    nogo_groups_killed: set[str] = set()
    nogo_applied_run = False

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

    def _apply_nogo(payload: dict[str, Any], *, source_job: str | None = None) -> None:
        nonlocal nogo_applied_run
        scope = str(payload.get("scope") or "run").strip().lower()
        if scope not in ("run", "group", "job"):
            scope = "run"
        grp = str(payload.get("group") or "").strip()
        jname = str(payload.get("job") or source_job or "").strip()
        if not grp and jname and jname in by_name:
            grp = by_name[jname].group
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
        print(
            runlog.paint(
                f"[vr-par] [NO-GO] scope={scope}{grp_tag} job={jname or '?'} gate={gate_nm} -> {reason}",
                "yellow",
            ),
            flush=True,
        )

        if scope == "run":
            st["nogo_triggered"] = True
            nogo_applied_run = True
            for nm in list(pending):
                pending.remove(nm)
                skipped_set.add(nm)
                st["skipped"].append(nm)
            for m_inf in inflight.values():
                if not m_inf.get("nogo_cancelled"):
                    m_inf["nogo_cancelled"] = True
                    ev = m_inf.get("cancel_event")
                    if ev is not None:
                        ev.set()
        elif scope == "group":
            if grp not in nogo_groups_killed:
                nogo_groups_killed.add(grp)
                st["nogo_groups"].append(grp)
            for nm in list(pending):
                if by_name[nm].group == grp:
                    pending.remove(nm)
                    skipped_set.add(nm)
                    st["skipped"].append(nm)
            for m_inf in inflight.values():
                if m_inf["job"].group == grp and not m_inf.get("nogo_cancelled"):
                    m_inf["nogo_cancelled"] = True
                    ev = m_inf.get("cancel_event")
                    if ev is not None:
                        ev.set()
        elif scope == "job":
            if jname:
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

    def _prune_orphans() -> None:
        changed = True
        while changed:
            changed = False
            for nm in list(pending):
                bad_ups = edges.get(nm, set()) & (fail_set | skipped_set)
                if bad_ups:
                    j = by_name[nm]
                    # Only skip if wait files don't already exist on disk
                    if not j.wait or not _wait_ready(j.wait, root):
                        pending.remove(nm)
                        skipped_set.add(nm)
                        st["skipped"].append(nm)
                        changed = True

    def _submit_job(
        job: Job,
        dev: int,
        var: Variant,
        cost_gb: float,
        *,
        vram_budget_gb: float | None = None,
    ) -> None:
        nonlocal running_cpu_jobs
        ctrl: EvalBatchController | None = None
        hot_st: HotEvalState | None = None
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
            init_bs = base_bs
            if var.profile_key in warm_eval_safe:
                init_bs = max(init_bs, warm_eval_safe[var.profile_key])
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
            hot_st = HotEvalState()

        hs_path: str | None = None
        sched_pid_val: int | None = ctrl.sched_pid if ctrl is not None else None
        sched_tok_val: str | None = ctrl.sched_token if ctrl is not None else None
        if ctrl is None and (not job.cpu) and runner is None:
            sched_pid_val = os.getpid()
            sched_tok_val = secrets.token_hex(16)
            safe_j = re.sub(r"[^A-Za-z0-9._-]+", "_", job.name)[:64]
            hs_path = os.path.join(log_dir, f".vr_sched_hs_{safe_j}_{sched_pid_val}.json")
            try:
                os.makedirs(log_dir, exist_ok=True)
                with open(hs_path, "w", encoding="utf-8") as hfh:
                    json.dump(
                        {
                            "job": job.name,
                            "scheduler_pid": sched_pid_val,
                            "token": sched_tok_val,
                            "fixed_batch": bool(job.fixed_batch),
                            "ts": time.time(),
                        },
                        hfh,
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
        cancel_ev = threading.Event()
        ram_recycle_ev = threading.Event()
        model_hint_val = plug.model_key(var.cmd) if hasattr(plug, "model_key") else None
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
            model_hint=model_hint_val,
            vram_budget_gb=vram_budget_gb,
        )
        if var.profile_key in warm_max_tokens and warm_max_tokens[var.profile_key] > 0:
            env.setdefault("VR_WARM_MAX_ACTIVE_TOKENS", str(warm_max_tokens[var.profile_key]))
        if warm_bs_override is not None:
            env["VR_WARM_EVAL_BS"] = str(int(warm_bs_override))
        if (not job.cpu) and dev in held_gpu_locks:
            env[gpu_lock_mod.GPU_LOCK_HELD_ENV] = gpu_lock_mod.format_held_env_value(
                held_gpu_locks[dev], env.get(gpu_lock_mod.GPU_LOCK_HELD_ENV)
            )

        def _on_hb(jname: str, hb: dict) -> None:
            new_phase = str(hb.get("phase") or "")
            cur_rec = monitor.active_jobs().get(jname) or {}
            now_m = time.monotonic()
            fields: dict[str, Any] = {
                "cur_bs": hb.get("bs") or (ctrl.cur_bs if ctrl else None),
            }
            if hb.get("done") is not None and hb.get("total"):
                new_done = int(hb.get("done"))
                old_done = cur_rec.get("done")
                fields["done"] = new_done
                fields["total"] = int(hb.get("total"))
                fields["done_phase"] = new_phase
                if old_done is None or new_done != int(old_done):
                    fields["done_changed_at"] = now_m
            if hb.get("sub_done") is not None:
                fields["sub_done"] = int(hb.get("sub_done") or 0)
                fields["sub_total"] = int(hb.get("sub_total") or 0)
                fields["sub_open"] = bool(hb.get("sub_open", False))
                if hb.get("sub_unit"):
                    fields["sub_unit"] = str(hb.get("sub_unit"))
                fields["sub_source"] = "hb"
            elif (
                hb.get("done") is not None
                and cur_rec.get("done") is not None
                and int(hb.get("done")) > int(cur_rec.get("done"))
                and str(cur_rec.get("sub_source") or "") == "hb"
            ):
                fields["sub_done"] = 0
                fields["sub_total"] = 0
                fields["sub_open"] = False
            if hb.get("gen_tokens") is not None:
                fields["gen_tokens"] = max(int(cur_rec.get("gen_tokens") or 0), int(hb.get("gen_tokens") or 0))
            if hb.get("tps") is not None and float(hb.get("tps") or 0.0) > 0.0:
                fields["tps"] = float(hb.get("tps"))
            # Preserve live sub-phase from EvalBatchClient ack when active (prevents outer
            # run_resumable_eval phase name from fighting inner step phase timers).
            ack_phase = str(ctrl.last_phase or "") if ctrl else ""
            if new_phase and (not ack_phase or new_phase == ack_phase):
                fields["phase"] = new_phase
                if new_phase != str(cur_rec.get("phase") or ""):
                    fields["phase_started"] = now_m
            monitor.update_job(jname, **fields)

        def _on_graph_mode(jname: str, mode: str) -> None:
            m_clean = str(mode or "").strip().lower()
            if m_clean:
                monitor.update_job(jname, graph_mode=m_clean)

        def _on_chain_task(jname: str, idx: int, total: int, task_name: str, is_fail: bool) -> None:
            cur_rec = monitor.active_jobs().get(jname) or {}
            if is_fail:
                monitor.update_job(jname, chain_fail=int(cur_rec.get("chain_fail") or 0) + 1)
                return
            if ctrl is not None:
                ctrl.reset_task_telemetry()
            monitor.update_job(
                jname,
                chain_idx=int(idx),
                chain_total=int(total),
                chain_task=str(task_name),
                phase="",
                phase_started=time.monotonic(),
                done=None,
                total=None,
                done_phase="",
                sub_done=0,
                sub_total=0,
                sub_open=False,
                sub_unit="",
                gen_tokens=0,
                decode_steps=0,
                tps=0.0,
                live_bs=0,
                remaining_items=0,
            )

        def _on_pid(jname: str, child_pid: int) -> None:
            sid_v = gpu_mod.sid_of(child_pid) if os.name == "posix" else None
            monitor.update_job(jname, pid=int(child_pid), sid=int(sid_v or 0))

        if runner is not None:
            fut = pool.submit(runner, job.name, launch_cmd, log_dir, timeout_s)
        else:
            fut = pool.submit(
                run_one,
                job.name,
                launch_cmd,
                log_dir,
                timeout_s,
                env=env,
                cwd=root,
                step_timeout_s=step_timeout_s,
                eta_overrun_ratio=eta_overrun_ratio,
                eval_ctrl=ctrl,
                on_heartbeat=_on_hb,
                on_graph_mode=_on_graph_mode,
                on_chain_task=_on_chain_task,
                on_pid=_on_pid,
                cancel_event=cancel_ev,
                ram_recycle_event=ram_recycle_ev,
            )

        lanes_now = 1
        if job.cpu:
            running_cpu_jobs += 1
        else:
            acct_used[dev] = acct_used.get(dev, 0.0) + cost_gb
            running_cnt[dev] = running_cnt.get(dev, 0) + 1
            lanes_now = running_cnt[dev]
            mk = plug.model_key(var.cmd) if hasattr(plug, "model_key") else None
            if mk:
                running_models[dev].add(mk)
        if job.group:
            running_groups[job.group] = running_groups.get(job.group, 0) + 1
        mk_launch = job_model_keys.get(job.name)
        if mk_launch:
            launched_models.add(mk_launch)

        meta = {
            "name": job.name,
            "job": job,
            "gpu": -1 if job.cpu else dev,
            "variant": var,
            "cost": cost_gb,
            "vram_budget_gb": vram_budget_gb,
            "started": time.monotonic(),
            "ctrl": ctrl,
            "hot_state": hot_st,
            "lanes_at_start": lanes_now,
            "hs_path": hs_path,
            "worker_tmpdir": worker_tmpdir,
            "cancel_event": cancel_ev,
            "ram_recycle_event": ram_recycle_ev,
            "ram_recycle_requested": False,
            "nogo_cancelled": False,
            "gpu_preempted": False,
        }
        inflight[fut] = meta
        monitor.register_job(
            job.name,
            {
                "gpu": -1 if job.cpu else dev,
                "started": meta["started"],
                "started_wall": time.time(),
                "vram_est": cost_gb,
                "live_peak_gb": 0.0,
                "eval_ctrl": ctrl,
                "cur_bs": ctrl.cur_bs if ctrl else (var.micro_bs or None),
            },
        )
        if not job.cpu:
            last_launch_ts[dev] = time.monotonic()

    try:
        while pending or inflight:
            # 1. Reap completed futures
            finished_futs = [f for f in list(inflight) if f.done()]
            for fut in finished_futs:
                meta = inflight.pop(fut)
                job: Job = meta["job"]
                var: Variant = meta["variant"]
                dev: int = meta["gpu"]
                cost_gb: float = meta["cost"]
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
                        lk_key = held_gpu_locks.pop(dev, None)
                        if lk_key is not None:
                            gpu_lock_mod.release_gpu_lock(lk_key)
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
                        "oom_count": int(ctrl.oom_count),
                        "solo_ooms": int(ctrl.solo_ooms),
                        "upshifts": int(getattr(hst_done, "upshifts", 0) or 0),
                        "final_bs": int(ctrl.cur_bs),
                        "oom_cap_bs": ctrl.oom_cap_bs,
                    }
                    if enable_warm_state and warm_state.enabled():
                        solo_oom_cap = ctrl.oom_cap_bs if not ctrl.oom_was_contention else None
                        safe_toks = (
                            int(ctrl.peak_active_tokens)
                            if (ok and int(getattr(ctrl, "peak_active_tokens", 0) or 0) > 0 and ctrl.oom_count == 0)
                            else None
                        )
                        warm_state.record_eval_bs_state(
                            var.profile_key,
                            safe_bs=ctrl.proven_safe_bs if ok else None,
                            oom_cap_bs=solo_oom_cap,
                            oom_context=ctrl.export_oom_context() if ctrl.oom_count > 0 else None,
                            max_active_tokens=safe_toks,
                            gpu_sig=gpu_sig,
                            namespace=scale or "",
                        )
                    ctrl.cleanup()
                hs_p = meta.get("hs_path")
                if hs_p:
                    try:
                        if os.path.exists(hs_p):
                            os.remove(hs_p)
                    except OSError:
                        pass
                wtmp = meta.get("worker_tmpdir")
                if wtmp:
                    shutil.rmtree(wtmp, ignore_errors=True)
                ram_warned_jobs.discard(job.name)
                ram_growth_alerted_jobs.discard(job.name)

                if not job.cpu:
                    tel_summary = build_job_telemetry_summary(
                        mon_rec,
                        job_name=job.name,
                        total_vram_gb=card_totals.get(dev, float(total_vram_gb)),
                        elapsed_s=elapsed_s,
                        scheduler_stats=sched_tel,
                    )
                    if tel_summary is not None:
                        write_job_telemetry_summary(log_dir, job.name, tel_summary)

                # Check cooperative GPU preemption (yielded GPU to a higher-priority preempting task -> auto-resume!)
                if meta.get("gpu_preempted"):
                    st["gpu_preempts"] = int(st.get("gpu_preempts", 0)) + 1
                    if running_cnt.get(dev, 0) == 0:
                        preempting_cards.discard(dev)
                    ready_after_ts[job.name] = time.monotonic() + 2.0
                    if job.name not in pending:
                        pending.insert(0, job.name)
                    continue

                # Check NO-GO preemption (sibling cancelled after another arm triggered NO-GO)
                if meta.get("nogo_cancelled"):
                    if job.name not in skipped_set:
                        skipped_set.add(job.name)
                        st["skipped"].append(job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, NOGO_EXIT_CODE)
                    continue

                # Check worker-emitted dynamic NO-GO exit code (rc=87) — never retry, never treat as crash
                if rc == NOGO_EXIT_CODE:
                    sig_doc = read_nogo_signal(nogo_signal_path)
                    if sig_doc is None or (
                        sig_doc.get("job") != job.name and str(sig_doc.get("scope") or "") != "run"
                    ):
                        tail_ng = _read_tail(log_path, max_bytes=4096)
                        ng_line = ""
                        for ln in reversed(tail_ng.splitlines()):
                            if "[NO-GO]" in ln:
                                ng_line = ln.strip()
                                break
                        sig_doc = {
                            "triggered": True,
                            "scope": job.nogo_scope or "run",
                            "group": job.group,
                            "job": job.name,
                            "gate": "worker_nogo",
                            "reason": ng_line or f"worker {job.name} exited with NOGO_EXIT_CODE={NOGO_EXIT_CODE}",
                            "metrics": {},
                            "exit_code": NOGO_EXIT_CODE,
                            "ts": time.time(),
                        }
                    _apply_nogo(sig_doc, source_job=job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, rc)
                    continue

                # Check deadline exit code
                if rc == DEADLINE_EXIT_CODE:
                    st["deadline_stopped"] = True
                    skipped_set.add(job.name)
                    st["skipped"].append(job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, rc)
                    continue

                # Post-run `done=` verification
                missing_done = _check_done_files(job.done, root) if (ok and job.done) else []
                if ok and missing_done:
                    ok = False
                    rc = 1

                if ok:
                    done_list.append((job.name, round(elapsed_s, 3)))
                    done_set.add(job.name)
                    live_peak = float(mon_rec.get("live_peak_gb") or 0.0)
                    siblings = [(v.micro_bs, v.profile_key) for v in variants_by_job.get(job.name, ())]
                    if not job.cpu and live_peak > 0.2:
                        learn_peaks(
                            prof,
                            profile_key=var.profile_key,
                            measured_peak_gb=live_peak,
                            sibling_rungs=siblings,
                            current_bs=var.micro_bs,
                        )
                        _save_vram_profile(profile_path, prof, scale)
                        if enable_warm_state and warm_state.enabled():
                            warm_state.record_vram_peak(
                                var.profile_key, live_peak, gpu_sig=gpu_sig, namespace=scale or ""
                            )
                    if not job.cpu:
                        perf.record_task(
                            pprof,
                            gpu=g_name,
                            family=var.family,
                            lanes=lanes_at_start,
                            task_s=elapsed_s,
                            batch=var.micro_bs or None,
                            peak_gb=live_peak if live_peak > 0 else None,
                            total_gb=card_totals.get(dev),
                            run_id=run_id or None,
                        )
                    if on_job_done:
                        on_job_done(job.name, True, elapsed_s, rc)
                    # Evaluate optional post-job NO-GO gates (`Job.nogo_gate` and `SchedOptions.nogo_check`)
                    verdict_doc: dict[str, Any] | None = None
                    if callable(job.nogo_gate):
                        ctx = {
                            "job": job.name,
                            "group": job.group,
                            "elapsed_s": elapsed_s,
                            "log_path": log_path,
                            "out": job.out,
                            "done": list(job.done),
                            "workdir": root,
                            "stats": st,
                        }
                        verdict_doc = _normalize_nogo_verdict(job.nogo_gate(ctx), job=job)
                    if verdict_doc is None and callable(nogo_check):
                        verdict_doc = _normalize_nogo_verdict(
                            nogo_check(job.name, True, rc, log_path, st),
                            job=job,
                        )
                    if verdict_doc is not None:
                        signal_nogo(
                            verdict_doc["reason"],
                            gate=verdict_doc["gate"],
                            scope=verdict_doc["scope"],
                            group=verdict_doc["group"],
                            job=verdict_doc["job"],
                            metrics=verdict_doc.get("metrics"),
                            signal_path=nogo_signal_path,
                            exit_process=False,
                        )
                        _apply_nogo(verdict_doc, source_job=job.name)
                    continue

                # Failure handling
                tail = _read_tail(log_path, max_bytes=32768)
                siblings = [(v.micro_bs, v.profile_key) for v in variants_by_job.get(job.name, ())]

                # A0. Zero-Trust worker recycle (rc=88 tainted isolation / rc=89 Host-RAM watchdog):
                # Respawn a brand-new OS process with fresh IPC nonce & TMPDIR without banning batch rungs
                # or consuming crash/OOM retry budgets — progress resumes from `.partial.jsonl` / `done_file`.
                if rc in (TAINTED_RECYCLE_EXIT_CODE, RAM_PRESSURE_RECYCLE_EXIT_CODE):
                    cur_recycles = taint_recycles.get(job.name, 0)
                    if rc == RAM_PRESSURE_RECYCLE_EXIT_CODE:
                        done_cnt = sum(1 for p in job.done if os.path.exists(os.path.join(root, p)))
                        last_step_i = int(getattr(ctrl, "last_step", 0) or 0) if ctrl is not None else 0
                        cur_sig = (done_cnt, last_step_i)
                        prev_sig = ram_last_progress_sig.get(job.name)
                        if prev_sig is not None and cur_sig <= prev_sig:
                            ram_zero_progress_recycles[job.name] = ram_zero_progress_recycles.get(job.name, 0) + 1
                        else:
                            ram_zero_progress_recycles[job.name] = 0
                        ram_last_progress_sig[job.name] = cur_sig
                        if ram_zero_progress_recycles[job.name] >= 2:
                            fail_list.append(
                                (
                                    job.name,
                                    f"Host-RAM watchdog aborted after {ram_zero_progress_recycles[job.name]} "
                                    f"consecutive zero-progress recycles (progress={cur_sig})",
                                )
                            )
                            fail_set.add(job.name)
                            if on_job_done:
                                on_job_done(job.name, False, elapsed_s, rc)
                            continue
                    if cur_recycles < max(0, int(max_taint_recycles)):
                        taint_recycles[job.name] = cur_recycles + 1
                        if rc == RAM_PRESSURE_RECYCLE_EXIT_CODE:
                            st["ram_recycles"] = int(st.get("ram_recycles", 0)) + 1
                            reason_lbl = "Host-RAM pressure watchdog"
                        else:
                            st["taint_recycles"] = int(st.get("taint_recycles", 0)) + 1
                            reason_lbl = "Zero-Trust taint boundary"
                        print(
                            runlog.paint(
                                f"[vr-par] Recycling worker {job.name} ({reason_lbl}, rc={rc}, "
                                f"recycle {cur_recycles + 1}/{int(max_taint_recycles)}) -> respawning clean OS process",
                                "yellow",
                            ),
                            flush=True,
                        )
                        ready_after_ts[job.name] = time.monotonic() + min(float(retry_backoff_s), 2.0)
                        pending.insert(0, job.name)
                        continue
                    fail_list.append((job.name, f"exceeded max_taint_recycles={max_taint_recycles} (last rc={rc})"))
                    fail_set.add(job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, rc)
                    continue

                # A. FlashAttention eviction guard (rc=86) -> configurable abort vs solo retry
                if rc == FLASH_EVICT_EXIT_CODE:
                    if str(flash_evict_policy).lower() == "abort":
                        fail_list.append((job.name, "FlashAttention evicted (rc=86, policy=abort)"))
                        fail_set.add(job.name)
                        for rem_nm in list(pending):
                            pending.remove(rem_nm)
                            skipped_set.add(rem_nm)
                            st["skipped"].append(rem_nm)
                        if on_job_done:
                            on_job_done(job.name, False, elapsed_s, rc)
                        continue
                    if evict_attempts.get(job.name, 0) < 1:
                        evict_attempts[job.name] = evict_attempts.get(job.name, 0) + 1
                        job.exclusive = True
                        ready_after_ts[job.name] = time.monotonic() + retry_backoff_s
                        pending.insert(0, job.name)
                        continue

                # B. Host-RAM SIGKILL (rc=137) -> step down rung cleanly & raise host_ram estimate
                if rc == 137 and oom_attempts.get(job.name, 0) < int(oom_retries):
                    oom_attempts[job.name] = oom_attempts.get(job.name, 0) + 1
                    st["oom_events"] += 1
                    if var.micro_bs > 1:
                        banned_rungs.setdefault(job.name, set()).add(var.micro_bs)
                    job.host_ram_gb = max(job.host_ram_gb * 1.5, 16.0)
                    ready_after_ts[job.name] = time.monotonic() + retry_backoff_s
                    pending.insert(0, job.name)
                    continue

                # C. CUDA OOM -> distinguish model-load OOM from batch-size OOM
                if is_oom_log(tail):
                    st["oom_events"] += 1
                    if is_model_load_oom_log(tail):
                        is_res_iso = is_resident_isolated_failure_log(tail)
                        # Only retry once solo if co-scheduled contention could have caused the load OOM;
                        # never blindly downshift batch rungs (`b64 -> b48 -> b32`) for a solo or resident model-load OOM.
                        if (not is_res_iso) and lanes_at_start > 1 and oom_attempts.get(job.name, 0) < 1:
                            oom_attempts[job.name] = oom_attempts.get(job.name, 0) + 1
                            job.exclusive = True
                            ready_after_ts[job.name] = time.monotonic() + retry_backoff_s
                            pending.insert(0, job.name)
                            continue
                        print(
                            f"[vr-par] Skipping batch-size OOM downshift for {job.name}: "
                            "log contains only model-load OOM (`from_pretrained`/`caching_allocator_warmup`)",
                            file=sys.stderr,
                            flush=True,
                        )
                        fail_list.append((job.name, "CUDA OOM during model load (not batch-size OOM)"))
                        fail_set.add(job.name)
                        if on_job_done:
                            on_job_done(job.name, False, elapsed_s, rc)
                        continue

                    parsed_gb = parse_oom_gb(tail)
                    learned = (
                        math.ceil(parsed_gb)
                        if parsed_gb and parsed_gb > 0
                        else round(max(cost_gb * 1.35, float(job.vram_gb) * 1.25), 2)
                    )
                    _drop_dead_profile(prof, var.profile_key, failed_bs=var.micro_bs, sibling_rungs=siblings)
                    prof[var.profile_key] = max(float(prof.get(var.profile_key, 0.0)), float(learned))
                    _save_vram_profile(profile_path, prof, scale)
                    if enable_warm_state and warm_state.enabled():
                        warm_state.record_vram_peak(
                            var.profile_key, float(learned), gpu_sig=gpu_sig, namespace=scale or ""
                        )
                    min_vram_floor[job.name] = max(min_vram_floor.get(job.name, 0.0), float(learned))
                    if len(variants_by_job.get(job.name, ())) > 1 and var.micro_bs > 1:
                        banned_rungs.setdefault(job.name, set()).add(var.micro_bs)
                    if oom_attempts.get(job.name, 0) < int(oom_retries):
                        oom_attempts[job.name] = oom_attempts.get(job.name, 0) + 1
                        ready_after_ts[job.name] = time.monotonic() + retry_backoff_s
                        pending.insert(0, job.name)
                        continue
                    fail_list.append((job.name, f"CUDA OOM after {oom_attempts.get(job.name, 0) + 1} attempts"))
                    fail_set.add(job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, rc)
                    continue

                # D. Non-OOM failure (including missing `done=` files):
                # Never blindly retry deterministic bypass/config/code errors (saves 10+ min of wasted I/O!).
                det_exc = None if missing_done else is_deterministic_nonretryable_log(tail)
                if det_exc is not None:
                    print(
                        runlog.paint(
                            f"[vr-par] Skipping retry for {job.name}: deterministic {det_exc} (rc={rc})",
                            "orange_red",
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                    fail_list.append((job.name, f"deterministic {det_exc} (rc={rc})"))
                    fail_set.add(job.name)
                    if on_job_done:
                        on_job_done(job.name, False, elapsed_s, rc)
                    continue

                if err_attempts.get(job.name, 0) < 1:
                    err_attempts[job.name] = err_attempts.get(job.name, 0) + 1
                    ready_after_ts[job.name] = time.monotonic() + retry_backoff_s
                    pending.insert(0, job.name)
                    continue

                reason = f"missing done files {missing_done}" if missing_done else f"exit rc={rc}"
                fail_list.append((job.name, reason))
                fail_set.add(job.name)
                if on_job_done:
                    on_job_done(job.name, False, elapsed_s, rc)

            # 1b. Poll live mid-run NO-GO IPC signal written by any inflight worker
            _poll_live_nogo()

            # 2. Prune orphans whose upstream producers failed or were NO-GO'd
            _prune_orphans()

            # 2b. Zero-wiring Model Disk RAII: evict HF `models--*` caches (incl. `blobs/`) whose last user exited
            _reap_exhausted_models()

            # 3. Check session deadline before admitting new work
            # 3b. Cooperative GPU lock preemption check: if another process requested preemption
            # and `allow_preempt_gpu_lock=True` (default), cleanly pause active workers on that card,
            # release the OS lock, and automatically re-queue them to resume once the requester finishes!
            if eff_exclusive_lock and eff_allow_preempt_lock and held_gpu_locks:
                for dev_h, lk_key_h in list(held_gpu_locks.items()):
                    if dev_h in preempting_cards:
                        continue
                    req_h = gpu_lock_mod.check_gpu_preempt_request(lk_key_h)
                    if req_h is None:
                        continue
                    card_metas = [m for m in inflight.values() if int(m.get("gpu", -1)) == dev_h]
                    req_desc = gpu_lock_mod.format_owner_summary(req_h)
                    if card_metas:
                        jnames = [str(m["name"]) for m in card_metas]
                        print(
                            runlog.paint(
                                f"[GPU-LOCK][PREEMPTED] Yielding {lk_key_h} to requester ({req_desc}); "
                                f"cleanly pausing {len(card_metas)} job(s) {jnames} to auto-resume after requester finishes!",
                                "yellow",
                            ),
                            file=sys.stderr,
                            flush=True,
                        )
                        preempting_cards.add(dev_h)
                        for m_p in card_metas:
                            m_p["gpu_preempted"] = True
                            ev_c = m_p.get("cancel_event")
                            if ev_c is not None:
                                ev_c.set()
                    else:
                        gpu_lock_mod.release_gpu_lock(held_gpu_locks.pop(dev_h))

            if pending and should_stop_for_deadline():
                st["deadline_stopped"] = True
                for nm in list(pending):
                    pending.remove(nm)
                    skipped_set.add(nm)
                    st["skipped"].append(nm)

            # 4. Two-tier disk space guard (warn then abort with rc=3)
            if pending:
                avail_disk = float(_disk_fn())
                if (not disk_warned) and disk_warn_gb > disk_abort_gb and avail_disk < float(disk_warn_gb):
                    disk_warned = True
                    print(
                        runlog.paint(
                            f"[vr-par][WARN] Disk free {avail_disk:.2f} GiB < {disk_warn_gb:.2f} GiB warn threshold",
                            "orange_red",
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                    if disk_notify:
                        try:
                            notify.warn(
                                "disk low",
                                detail=f"Disk free {avail_disk:.2f} GiB < {disk_warn_gb:.2f} GiB",
                            )
                        except Exception:
                            pass
                if avail_disk < float(disk_abort_gb):
                    st["disk_full"] = True
                    if disk_notify:
                        try:
                            notify.send(
                                f"Disk free {avail_disk:.2f} GiB < {disk_abort_gb:.2f} GiB; aborting {len(pending)} pending jobs.",
                                title="velarun disk full",
                            )
                        except Exception:
                            pass
                    for nm in list(pending):
                        pending.remove(nm)
                        skipped_set.add(nm)
                        st["skipped"].append(nm)

            # Helper to fetch live GPU used/util/RAM at most once per main-loop iteration,
            # reusing Monitor's background snapshot when fresh instead of double-querying.
            iter_snapshot_loaded = False
            iter_live_used: dict[int, float] = {}
            iter_live_util: dict[int, float] = {}
            iter_avail_ram: float | None = None
            snap_fresh_s = max(float(sample_s), 1.5)

            def _ensure_iter_telemetry() -> tuple[dict[int, float], dict[int, float], float | None]:
                nonlocal iter_snapshot_loaded, iter_live_used, iter_live_util, iter_avail_ram
                if iter_snapshot_loaded:
                    return iter_live_used, iter_live_util, iter_avail_ram
                iter_snapshot_loaded = True
                if sample_s > 0:
                    s_used, s_util, s_ram, s_age = monitor.snapshot()
                    if s_age <= snap_fresh_s:
                        iter_live_used = s_used
                        iter_live_util = s_util
                        iter_avail_ram = s_ram
                        return iter_live_used, iter_live_util, iter_avail_ram
                iter_live_used = _used_fn() if _used_fn is not None else {}
                iter_live_util = {}
                iter_avail_ram = _ram_fn() if _ram_fn is not None else None
                return iter_live_used, iter_live_util, iter_avail_ram

            # 5. Manage live hot-eval-bs upshift for active eval jobs
            if inflight and enable_hot_eval_bs:
                live_used, live_util, _ = _ensure_iter_telemetry()
                pend_shareable_vram = [
                    float(by_name[n].vram_gb)
                    for n in pending
                    if not by_name[n].cpu
                    and not by_name[n].exclusive
                    and edges.get(n, set()).issubset(done_set)
                ]
                min_shareable_peer_gb = min(pend_shareable_vram) if pend_shareable_vram else None
                for meta in inflight.values():
                    ctrl = meta.get("ctrl")
                    hst = meta.get("hot_state")
                    dev = meta.get("gpu", -1)
                    if ctrl is None or hst is None or dev < 0:
                        continue
                    # Only reserve VRAM for a pending peer if a peer can actually co-schedule onto this card.
                    # Default max_per_card=0 means unlimited (effective 16); max_per_card=1 means single-lane.
                    job_obj = meta.get("job")
                    eff_mpc = int(max_per_card) if int(max_per_card) > 0 else 16
                    card_can_cosched = (
                        eff_mpc > running_cnt.get(dev, 1)
                        and not bool(getattr(job_obj, "exclusive", False))
                    )
                    peer_min_gb = min_shareable_peer_gb if card_can_cosched else None
                    cur_u = float(live_used.get(dev, meta["cost"]))
                    mon_cur_rec = monitor.active_jobs().get(meta["name"]) or {}
                    live_proc_gb = float(mon_cur_rec.get("live_cur_gb") or 0.0)
                    worker_torch_gb = float(getattr(ctrl, "torch_reserved_gb", 0.0) or 0.0)
                    eff_proc_vram_gb = (
                        live_proc_gb
                        if live_proc_gb > 0.0
                        else (worker_torch_gb if worker_torch_gb > 0.0 else None)
                    )
                    unalloc_other = sum(
                        max(0.0, float(m2["cost"]) - float(monitor.active_jobs().get(m2["name"], {}).get("live_cur_gb") or 0.0))
                        for m2 in inflight.values()
                        if m2 is not meta and m2.get("gpu") == dev
                    )
                    def _on_hot_upshift(
                        jname: str,
                        old_bs: int,
                        new_b: int,
                        pred_gb: float,
                        _m: dict[str, Any] = meta,
                        _d: int = dev,
                    ) -> None:
                        prev_cost = float(_m["cost"])
                        next_cost = max(prev_cost, float(pred_gb))
                        if next_cost > prev_cost:
                            _m["cost"] = next_cost
                            acct_used[_d] = acct_used.get(_d, 0.0) + (next_cost - prev_cost)
                        print(
                            f"{runlog.paint('[vr-par]', 'bold_blue')} {jname}  "
                            f"{runlog.paint(f'B{old_bs} → B{new_b}', 'green')}  gpu{_d}",
                            flush=True,
                        )

                    new_bs = manage_dyn_eval_bs(
                        ctrl,
                        hst,
                        card_used_gb=cur_u,
                        card_total_gb=card_totals.get(dev, float(total_vram_gb)),
                        reserve_gb=eff_reserve,
                        budget_gb=budget_by_card.get(dev),
                        gpu_util_pct=live_util.get(dev),
                        running_on_card=running_cnt.get(dev, 1),
                        unalloc_other_gb=unalloc_other,
                        allow_multilane=allow_multilane_upshift,
                        pending_peer_min_vram_gb=peer_min_gb,
                        proc_vram_gb=eff_proc_vram_gb,
                        on_upshift=_on_hot_upshift,
                    )
                    if new_bs is not None:
                        st["hot_upshifts"] += 1
                    # Always display the worker-confirmed batch size, active phase, and live sub/decode
                    # telemetry (from ack / heartbeat), resetting stale progress on phase transitions.
                    cur_rec = monitor.active_jobs().get(meta["name"]) or {}
                    upd_fields: dict[str, Any] = {}
                    if ctrl.cur_bs > 0:
                        upd_fields["cur_bs"] = ctrl.cur_bs
                    if getattr(ctrl, "live_bs_reported", False):
                        upd_fields["live_bs"] = int(getattr(ctrl, "last_live_bs", 0) or 0)
                    if int(getattr(ctrl, "last_total_items", 0) or 0) > 0:
                        upd_fields["remaining_items"] = int(ctrl.last_total_items)
                    phase_switched = False
                    if ctrl.last_phase:
                        old_phase = str(cur_rec.get("phase") or "")
                        if ctrl.last_phase != old_phase:
                            phase_switched = True
                            upd_fields["phase"] = ctrl.last_phase
                            upd_fields["phase_started"] = time.monotonic()
                            upd_fields["gen_tokens"] = 0
                            upd_fields["decode_steps"] = 0
                            upd_fields["tps"] = 0.0
                            upd_fields["sub_done"] = 0
                            upd_fields["sub_total"] = 0
                            upd_fields["sub_open"] = False
                            upd_fields["sub_unit"] = ""
                            # Only clear (done/total) if it belonged to the old sub-phase (keep outer global progress!)
                            if old_phase and str(cur_rec.get("done_phase") or "") == old_phase:
                                upd_fields["done"] = None
                                upd_fields["total"] = None
                    if ctrl.gen_tokens > 0:
                        upd_fields["gen_tokens"] = int(ctrl.gen_tokens)
                    if ctrl.decode_steps > 0:
                        upd_fields["decode_steps"] = int(ctrl.decode_steps)
                    if ctrl.last_tokens_per_sec > 0.0:
                        upd_fields["tps"] = float(ctrl.last_tokens_per_sec)
                    if ctrl.sub_done > 0:
                        upd_fields["sub_done"] = int(ctrl.sub_done)
                        upd_fields["sub_total"] = int(ctrl.sub_total)
                        upd_fields["sub_open"] = bool(ctrl.sub_open)
                        upd_fields["sub_unit"] = str(ctrl.sub_unit or "sub")
                        upd_fields["sub_source"] = "ack"
                    elif (not phase_switched) and str(cur_rec.get("sub_source") or "") == "ack" and int(cur_rec.get("sub_done") or 0) > 0:
                        upd_fields["sub_done"] = 0
                        upd_fields["sub_total"] = 0
                        upd_fields["sub_open"] = False
                    if upd_fields:
                        monitor.update_job(meta["name"], **upd_fields)

            # 5b. Live Host-RAM Watchdog (Zero-Trust pre-OOM-kill safeguard for all inflight jobs)
            if inflight and (ram_warn_gb > 0 or ram_recycle_gb > 0 or ram_growth_alert_gb > 0):
                _, _, cur_avail_ram = _ensure_iter_telemetry()
                active_snap = monitor.active_jobs()
                all_inflight = list(inflight.values())
                if all_inflight:
                    for m_g in all_inflight:
                        nm_g = m_g["name"]
                        rec_g = active_snap.get(nm_g) or {}
                        live_r = float(rec_g.get("live_rss_gb") or 0.0)
                        base_r = rec_g.get("rss_baseline_gb")
                        if (
                            ram_growth_alert_gb > 0
                            and base_r is not None
                            and (live_r - float(base_r)) >= float(ram_growth_alert_gb)
                            and nm_g not in ram_growth_alerted_jobs
                        ):
                            ram_growth_alerted_jobs.add(nm_g)
                            print(
                                runlog.paint(
                                    f"[ALERT][HOST_RAM_GROWTH] job={nm_g} rss={live_r:.2f}GiB "
                                    f"(+{live_r - float(base_r):.2f}GiB above baseline {float(base_r):.2f}GiB)!",
                                    "orange_red",
                                ),
                                flush=True,
                            )
                    if cur_avail_ram is not None:
                        if ram_warn_gb > 0 and cur_avail_ram < float(ram_warn_gb):
                            for m_g in all_inflight:
                                nm_g = m_g["name"]
                                if nm_g not in ram_warned_jobs:
                                    ram_warned_jobs.add(nm_g)
                                    print(
                                        runlog.paint(
                                            f"[ALERT][HOST_RAM_LOW] job={nm_g} avail_ram={cur_avail_ram:.2f}GiB "
                                            f"< warn={ram_warn_gb:.1f}GiB (recycle_floor={ram_recycle_gb:.1f}GiB)!",
                                            "orange_red",
                                        ),
                                        flush=True,
                                    )
                        if ram_recycle_gb > 0 and cur_avail_ram < float(ram_recycle_gb):
                            now_ram_m = time.monotonic()
                            if (now_ram_m - last_low_ram_ts) >= max(0.25, min(2.0, float(sample_s or 1.0))):
                                low_ram_streak += 1
                                last_low_ram_ts = now_ram_m
                            if low_ram_streak >= 2:
                                # Pick the highest-RSS eligible worker to recycle cleanly before kernel OOM-kill
                                elig = [
                                    m_g
                                    for m_g in all_inflight
                                    if (not m_g.get("ram_recycle_requested"))
                                    and taint_recycles.get(m_g["name"], 0) < max(0, int(max_taint_recycles))
                                ]
                                if elig:
                                    victim = max(
                                        elig,
                                        key=lambda m_x: float((active_snap.get(m_x["name"]) or {}).get("live_rss_gb") or 0.0),
                                    )
                                    victim["ram_recycle_requested"] = True
                                    low_ram_streak = 0
                                    ev_rr = victim.get("ram_recycle_event")
                                    if ev_rr is not None:
                                        print(
                                            runlog.paint(
                                                f"[ALERT][HOST_RAM_RECYCLE] avail_ram={cur_avail_ram:.2f}GiB "
                                                f"< {ram_recycle_gb:.1f}GiB — recycling {victim['name']} cleanly "
                                                "to prevent VM OOM-kill!",
                                                "orange_red",
                                            ),
                                            flush=True,
                                        )
                                        ev_rr.set()
                        else:
                            low_ram_streak = 0

            # 6. Admit ready jobs
            now_m = time.monotonic()
            ready_names = [
                nm for nm in pending
                if edges.get(nm, set()).issubset(done_set)
                and now_m >= ready_after_ts.get(nm, 0.0)
                and _wait_ready(by_name[nm].wait, root)
            ]

            if ready_names:
                # 6a. Admit CPU-only jobs
                cpu_limit = max(1, int(cpu_cap)) if cpu_cap > 0 else max(2, gpu_profile.cpu_count() // 2)
                for nm in list(ready_names):
                    j = by_name[nm]
                    if not j.cpu:
                        continue
                    if running_cpu_jobs >= cpu_limit:
                        continue
                    if j.group and j.group in g_caps and running_groups.get(j.group, 0) >= g_caps[j.group]:
                        continue
                    pending.remove(nm)
                    ready_names.remove(nm)
                    var = variants_by_job[nm][0]
                    _submit_job(j, -1, var, 0.0)

                # 6b. Admit GPU jobs via multi-dimensional vector bin-packing
                gpu_ready = [nm for nm in ready_names if not by_name[nm].cpu]
                if gpu_ready:
                    live_used, _live_util, avail_ram = _ensure_iter_telemetry()
                    ram_res = (
                        float(ram_reserve_gb)
                        if float(ram_reserve_gb) > 0
                        else dynamic_ram_reserve_gb(avail_ram)
                    )
                    ram_rem = max(0.0, avail_ram - ram_res) if avail_ram is not None else None
                    cpu_rem = None
                    if cpu_probe:
                        l1, ncpu = gpu_mod.cpu_load()
                        cpu_rem = max(1.0, float(ncpu) - l1)

                    acct_rem_by_card = {
                        g: max(0.0, budget_by_card[g] - acct_used.get(g, 0.0))
                        for g in card_ids
                    }
                    free_rem_by_card = {
                        g: (
                            max(0.0, card_totals[g] - eff_reserve - float(live_used[g]))
                            if g in live_used
                            else acct_rem_by_card[g]
                        )
                        for g in card_ids
                    }
                    slot_cap_by_card = {
                        g: (
                            max(0, int(max_per_card) - running_cnt.get(g, 0))
                            if max_per_card > 0
                            else max(1, 16 - running_cnt.get(g, 0))
                        )
                        for g in card_ids
                    }
                    group_rem = {
                        grp: max(0, cap - running_groups.get(grp, 0))
                        for grp, cap in g_caps.items()
                    }

                    cands: list[dict[str, Any]] = []
                    for nm in gpu_ready:
                        j = by_name[nm]
                        all_v = variants_by_job[nm]
                        banned = banned_rungs.get(nm, set())
                        usable = [v for v in all_v if v.micro_bs not in banned] or [all_v[-1]]
                        opts = []
                        for v in usable:
                            cost = _effective_variant_vram(j, v, all_v)
                            opts.append({
                                "m": v.micro_bs,
                                "a": v.grad_accum,
                                "cmd": v.cmd,
                                "fam": v.family,
                                "pkey": v.profile_key,
                                "eff": v.eff,
                                "cost": cost,
                                "need": cost,
                                "variant": v,
                            })
                        cands.append({
                            "name": nm,
                            "prio_w": round(1.0 + 0.15 * (rk.get(nm, 0.0) / max_rk), 4),
                            "exclusive": j.exclusive,
                            "card_cap": int(j.mpc or 0),
                            "cores": 1.0,
                            "host_ram_gb": j.host_ram_gb,
                            "group": j.group,
                            "model_key": plug.model_key(j.cmd) if hasattr(plug, "model_key") else None,
                            "opts": opts,
                        })

                    # Machine-wide OS-kernel exclusive GPU lock + NVML foreign-process anti-collision guard:
                    # Never co-load two models from separate agents/processes onto the same GPU!
                    ext_blocked: dict[int, tuple[str, Any]] = {}
                    probed_locks: list[int] = []
                    if eff_exclusive_lock:
                        lead_lbl = gpu_ready[0]
                        for g in card_ids:
                            if g in preempting_cards:
                                ext_blocked[g] = ("preempting", None)
                                continue
                            if running_cnt.get(g, 0) > 0:
                                continue
                            if g not in held_gpu_locks:
                                ok_lk, lk_key, owner_inf = gpu_lock_mod.try_acquire_gpu_lock(
                                    g,
                                    owner="velarun",
                                    label=lead_lbl,
                                    allow_preempt=eff_allow_preempt_lock,
                                )
                                if not ok_lk:
                                    ext_blocked[g] = ("lock", owner_inf)
                                    if eff_preempt_lock and isinstance(owner_inf, dict) and owner_inf:
                                        tpid_p = int(owner_inf.get("pid") or 0)
                                        if owner_inf.get("allow_preempt", True) is False:
                                            if protected_logged_card.get(g) != tpid_p:
                                                protected_logged_card[g] = tpid_p
                                                print(
                                                    runlog.paint(
                                                        f"[GPU-LOCK] Preemption requested for {lk_key}, but current holder "
                                                        f"({gpu_lock_mod.format_owner_summary(owner_inf)}) set allow_preempt=False. "
                                                        "Waiting politely in queue...",
                                                        "yellow",
                                                    ),
                                                    file=sys.stderr,
                                                    flush=True,
                                                )
                                                ext_lock_last_log = time.monotonic()
                                        elif tpid_p > 0 and preempt_sent_for_card.get(g) != tpid_p:
                                            sent_p, _ = gpu_lock_mod.request_gpu_preempt(
                                                lk_key,
                                                requester_owner="velarun",
                                                requester_label=lead_lbl,
                                                owner_info=owner_inf,
                                            )
                                            if sent_p:
                                                preempt_sent_for_card[g] = tpid_p
                                                print(
                                                    runlog.paint(
                                                        f"[GPU-LOCK][PREEMPT] Requesting cooperative yield of {lk_key} from "
                                                        f"({gpu_lock_mod.format_owner_summary(owner_inf)})...",
                                                        "cyan",
                                                    ),
                                                    file=sys.stderr,
                                                    flush=True,
                                                )
                                                ext_lock_last_log = time.monotonic()
                                    continue
                                foreign_hit = _detect_foreign_cuda_proc(g)
                                if foreign_hit is not None:
                                    gpu_lock_mod.release_gpu_lock(lk_key)
                                    ext_blocked[g] = ("nvml", foreign_hit)
                                    continue
                                preempt_sent_for_card.pop(g, None)
                                protected_logged_card.pop(g, None)
                                held_gpu_locks[g] = lk_key
                                probed_locks.append(g)
                    avail_cards = [g for g in card_ids if g not in ext_blocked]

                    if not avail_cards:
                        now_lk = time.monotonic()
                        g0_b = card_ids[0]
                        b_kind, b_info = ext_blocked[g0_b]
                        if b_kind == "preempting":
                            admit_plan = []
                        else:
                            if ext_lock_wait_since is None:
                                ext_lock_wait_since = now_lk
                            waited_lk = now_lk - ext_lock_wait_since
                            g0_key = gpu_lock_mod.gpu_lock_key(g0_b)
                            if eff_lock_timeout_s <= 0.0 or waited_lk >= eff_lock_timeout_s:
                                if b_kind == "nvml":
                                    t_msg = gpu_lock_mod.format_timeout_message(
                                        g0_key,
                                        waited_s=waited_lk,
                                        timeout_s=eff_lock_timeout_s,
                                        foreign_pid=b_info[0],
                                        foreign_vram_gb=b_info[1],
                                    )
                                else:
                                    t_msg = gpu_lock_mod.format_timeout_message(
                                        g0_key,
                                        waited_s=waited_lk,
                                        timeout_s=eff_lock_timeout_s,
                                        owner_info=b_info,
                                    )
                                print(runlog.paint(t_msg, "orange_red"), file=sys.stderr, flush=True)
                                for nm_b in list(gpu_ready):
                                    if nm_b in pending:
                                        pending.remove(nm_b)
                                        fail_list.append((nm_b, t_msg))
                                        fail_set.add(nm_b)
                                        if on_job_done:
                                            on_job_done(nm_b, False, waited_lk, 1)
                                ext_lock_wait_since = None
                                admit_plan = []
                            else:
                                if (now_lk - ext_lock_last_log) >= 15.0:
                                    if b_kind == "nvml":
                                        w_msg = gpu_lock_mod.format_wait_message(
                                            g0_key,
                                            waited_s=waited_lk,
                                            timeout_s=eff_lock_timeout_s,
                                            foreign_pid=b_info[0],
                                            foreign_vram_gb=b_info[1],
                                        )
                                    else:
                                        w_msg = gpu_lock_mod.format_wait_message(
                                            g0_key,
                                            owner_info=b_info,
                                            waited_s=waited_lk,
                                            timeout_s=eff_lock_timeout_s,
                                        )
                                    print(runlog.paint(w_msg, "yellow"), file=sys.stderr, flush=True)
                                    ext_lock_last_log = now_lk
                                admit_plan = []
                    else:
                        ext_lock_wait_since = None
                        admit_plan = plan_admit(
                            cands,
                            cards=avail_cards,
                            acct_rem_by_card=acct_rem_by_card,
                            free_rem_by_card=free_rem_by_card,
                            slot_cap_by_card=slot_cap_by_card,
                            running_cnt_by_card=running_cnt,
                            running_models_by_card=running_models,
                            card_total_gb=card_totals,
                            cpu_rem=cpu_rem,
                            ram_rem=ram_rem,
                            group_rem=group_rem,
                            perf_profile=pprof,
                            gpu_name=g_name,
                            enable_rollout=enable_rollout,
                            edges=edges,
                        )

                        # Solo fallback: ONLY on an idle, lock-owned, foreign-free card (never collide with another agent!)
                        if not admit_plan and not inflight and cands and avail_cards:
                            idle_g = avail_cards[0]
                            top_c = max(cands, key=lambda c: c["prio_w"])
                            smallest_opt = min(top_c["opts"], key=lambda o: o["cost"])
                            admit_plan = [(idle_g, top_c, smallest_opt)]

                    admitted_now = 0
                    # Compute per-process VR_VRAM_BUDGET_GB when co-scheduling multiple workers on the same GPU card
                    # so process #1 never grabs 100% of card VRAM into its t=0 KV pool and starves process #2!
                    admit_by_dev: dict[int, list[tuple[str, float]]] = {}
                    for d_a, c_a, o_a in admit_plan:
                        if c_a["name"] in pending:
                            admit_by_dev.setdefault(d_a, []).append((c_a["name"], float(o_a["cost"])))
                    eff_mpc_lim = int(max_per_card) if int(max_per_card) > 0 else 16
                    for dev, cand, opt in admit_plan:
                        nm = cand["name"]
                        if nm not in pending:
                            continue
                        if start_gap_s > 0 and running_cnt.get(dev, 0) > 0:
                            last_t = last_launch_ts.get(dev, 0.0)
                            if (time.monotonic() - last_t) < float(start_gap_s):
                                continue
                        j_obj = by_name[nm]
                        j_cost = float(opt["cost"])
                        proc_vram_budget: float | None = None
                        if (not j_obj.cpu) and (not j_obj.exclusive) and eff_mpc_lim > 1:
                            # Gather all concurrent / co-admitted / co-schedulable shareable lanes on this card
                            card_bgt = float(budget_by_card.get(dev, card_totals.get(dev, float(total_vram_gb))))
                            inflight_on_dev = [
                                (str(m_d["name"]), float(m_d["cost"]))
                                for m_d in inflight.values()
                                if int(m_d.get("gpu", -1)) == dev
                            ]
                            planned_on_dev = [
                                (n_d, c_d)
                                for (n_d, c_d) in admit_by_dev.get(dev, ())
                                if n_d != nm and n_d not in {x[0] for x in inflight_on_dev}
                            ]
                            # Also account for pending shareable peer(s) that fit alongside this job on `dev`
                            # even if staggered across adjacent ticks (e.g. start_gap_s > 0)!
                            known_names = {nm} | {x[0] for x in inflight_on_dev} | {x[0] for x in planned_on_dev}
                            peer_costs_extra: list[tuple[str, float]] = []
                            rem_bgt = card_bgt - j_cost - sum(c for _, c in inflight_on_dev) - sum(c for _, c in planned_on_dev)
                            cur_lanes = 1 + len(inflight_on_dev) + len(planned_on_dev)
                            for p_nm in pending:
                                if cur_lanes >= eff_mpc_lim:
                                    break
                                if p_nm in known_names:
                                    continue
                                pj = by_name[p_nm]
                                if pj.cpu or pj.exclusive or not edges.get(p_nm, set()).issubset(done_set):
                                    continue
                                p_c = float(pj.vram_gb)
                                if p_c <= rem_bgt:
                                    peer_costs_extra.append((p_nm, p_c))
                                    rem_bgt -= p_c
                                    cur_lanes += 1
                            all_peers = inflight_on_dev + planned_on_dev + peer_costs_extra
                            if all_peers:
                                tot_c = j_cost + sum(c for _, c in all_peers)
                                sum_other = sum(c for _, c in all_peers)
                                max_share = max(j_cost, card_bgt - sum_other)
                                prop_share = card_bgt * (j_cost / max(1e-6, tot_c))
                                proc_vram_budget = round(max(j_cost, min(max_share, prop_share)), 2)
                        pending.remove(nm)
                        _submit_job(j_obj, dev, opt["variant"], j_cost, vram_budget_gb=proc_vram_budget)
                        admitted_now += 1
                    # Release any speculatively probed locks for cards that received no job on this tick
                    for g_p in probed_locks:
                        if running_cnt.get(g_p, 0) == 0 and g_p in held_gpu_locks:
                            gpu_lock_mod.release_gpu_lock(held_gpu_locks.pop(g_p))
                    if admitted_now > 0:
                        starve_since = None

            # 6c. Deadlock / starvation escape when nothing is running and nothing is ready
            if pending and not inflight:
                if not ready_names:
                    # All pending jobs are waiting on external `wait=` files or cyclic deps
                    if starve_since is None:
                        starve_since = time.monotonic()
                    elif starvation_timeout_s > 0 and (time.monotonic() - starve_since) >= float(starvation_timeout_s):
                        for nm in list(pending):
                            pending.remove(nm)
                            skipped_set.add(nm)
                            st["skipped"].append(nm)
                        print(
                            f"[vr-par] starvation/orphan deadlock escape after {starvation_timeout_s:.0f}s; "
                            f"skipped {len(st['skipped'])} blocked job(s)",
                            file=sys.stderr,
                            flush=True,
                        )
            else:
                starve_since = None

            # 7. Periodic heartbeat log (every 10th beat by default swaps to UTC+8 + mode + [phase elapsed] snapshot)
            if heartbeat_s > 0 and (time.monotonic() - last_hb_log) >= heartbeat_s:
                hb_tick_n += 1
                print(
                    monitor.format_fill_line(
                        done_n=len(done_list),
                        fail_n=len(fail_list),
                        pending_n=len(pending),
                        total_vram_by_card=card_totals,
                        hb_tick=hb_tick_n,
                    ),
                    flush=True,
                )
                last_hb_log = time.monotonic()

            if pending or inflight:
                wait_s = max(0.01, float(admit_retry_s))
                if inflight:
                    futures_wait(list(inflight), timeout=wait_s, return_when=FIRST_COMPLETED)
                else:
                    time.sleep(wait_s)
    finally:
        monitor.stop()
        pool.shutdown(wait=True)
        for _g_rem, _lk_rem in list(held_gpu_locks.items()):
            gpu_lock_mod.release_gpu_lock(_lk_rem)
        held_gpu_locks.clear()
        for _g_pr in list(preempt_sent_for_card):
            gpu_lock_mod.clear_gpu_preempt_request(_g_pr, requester_pid=os.getpid())
        preempt_sent_for_card.clear()

    wall_s = round(time.monotonic() - t_batch0, 2)
    st["wall_s"] = wall_s
    _save_vram_profile(profile_path, prof, scale)
    if perf_path:
        perf.record_run(
            pprof,
            gpu=g_name,
            run_id=run_id or None,
            cards=len(card_ids),
            n_tasks=len(done_list),
            wall_s=wall_s,
            families=list(base_fam.values()),
        )
        perf.save(pprof, perf_path)

    if write_failed_json:
        try:
            fail_doc = {
                "names": [nm for nm, _ in fail_list],
                "reasons": {nm: rsn for nm, rsn in fail_list},
                "skipped": list(st.get("skipped") or []),
                "disk_full": bool(st.get("disk_full")),
                "deadline_stopped": bool(st.get("deadline_stopped")),
                "nogo_triggered": bool(st.get("nogo_triggered")),
                "nogo": st.get("nogo"),
                "nogo_jobs": list(st.get("nogo_jobs") or []),
            }
            fp = os.path.join(log_dir, ".failed.json")
            tmp = f"{fp}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(fail_doc, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, fp)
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
        self.state_dir = os.path.abspath(
            state_dir or os.environ.get("VR_STATE_DIR") or os.path.join(self.workdir, "logs", "runner")
        )
        self.plugin = load_plugin(plugin)
        self.notifier = notifier

    def run(self, manifest: Manifest | str, options: SchedOptions | None = None) -> RunResult:
        opts = options or SchedOptions()
        m = Manifest.parse(manifest, default_vram=self.plugin.default_vram_gb()) if isinstance(manifest, str) else manifest
        tuples, attrs = m.as_tuples_and_attrs()

        run_id = opts.run_id or os.environ.get("VR_RUN_ID") or time.strftime("run-%Y%m%d-%H%M%S")
        log_dir = opts.log_dir or os.path.join(self.state_dir, run_id)
        prof_path = (
            opts.profile_path or os.path.join(self.state_dir, "vram_profile.json")
            if (opts.persist_vram_profile or bool(opts.profile_path))
            else ""
        )
        perf_path = (
            opts.perf_path or os.path.join(self.state_dir, "perf_profile.json")
            if (opts.persist_perf_profile or bool(opts.perf_path))
            else ""
        )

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

        # Colab sub-L4 GPU floor fallback guard: even when `Scheduler` is invoked directly on Colab
        # without `run_colab_launcher`, fail fast on silently downgraded Tesla T4 / V100 runtimes
        # instead of crawling at b1 (override with `VR_ALLOW_SUB_L4=1`).
        if (
            not opts.dry_run
            and not opts.no_gpu_probe
            and detected
            and any(not j.cpu for j in m.jobs)
        ):
            from velarun.host.detector import is_colab

            if is_colab():
                from velarun.host.colab_runner import check_min_gpu_spec

                check_min_gpu_spec(query_smi=True)

        if opts.dry_run:
            edges = build_edges(m.jobs, attrs, plugin=self.plugin)
            fams = {j.name: self.plugin.shape_key(j.cmd, self.plugin.profile_namespace()) for j in m.jobs}
            pprof = perf.load(perf_path) if perf_path else perf.new_profile()
            est = estimates_s(m.jobs, pprof, g_name, fams)
            costs = {j.name: (0.0 if j.cpu else j.vram_gb) for j in m.jobs}
            span, place = make_span(m.jobs, edges, est, costs, g_ids, tot_vram, attrs=attrs, max_per_card=opts.max_per_card)
            return RunResult(
                done=[],
                fails=[],
                skipped=[],
                wall_s=0.0,
                rc=0,
                stats={"dry_run": True, "estimated_makespan_s": span, "placement": place},
            )

        st: dict[str, Any] = {}
        done, fails = run_batch(
            m.jobs,
            tot_vram,
            log_dir,
            opts.timeout_s,
            stats=st,
            free_probe=None if opts.no_gpu_probe else gpu_used,
            cpu_probe=not opts.no_cpu_probe,
            ram_probe=(lambda: None) if opts.no_ram_probe else None,
            disk_warn_gb=opts.disk_warn_gb,
            disk_abort_gb=opts.disk_abort_gb,
            disk_notify=not opts.no_disk_notify,
            budget_ratio=opts.budget_ratio,
            reserve_gb=opts.reserve_gb,
            ram_reserve_gb=opts.ram_reserve_gb,
            ram_warn_gb=opts.ram_warn_gb,
            ram_recycle_gb=opts.ram_recycle_gb,
            task_offset=opts.task_offset,
            task_total=opts.task_total,
            ram_growth_alert_gb=opts.ram_growth_alert_gb,
            isolate_worker_tmpdir=opts.isolate_worker_tmpdir,
            max_taint_recycles=opts.max_taint_recycles,
            min_job_gb=opts.min_job_gb,
            peak_margin=opts.peak_margin,
            max_per_card=opts.max_per_card,
            oom_retries=opts.oom_retries,
            retry_backoff_s=opts.retry_backoff_s,
            admit_retry_s=opts.admit_retry_s,
            sample_s=opts.sample_s,
            heartbeat_s=opts.heartbeat_s,
            step_timeout_s=opts.step_timeout_s,
            eta_overrun_ratio=opts.eta_overrun_ratio,
            profile_path=prof_path,
            perf_path=perf_path,
            attrs=attrs,
            group_caps=opts.group_caps,
            gpu_ids=g_ids,
            gpu_name=g_name,
            cpu_cap=opts.cpu_cap,
            workdir=self.workdir,
            plugin=self.plugin,
            run_id=run_id,
            enable_hot_eval_bs=opts.enable_hot_eval_bs,
            enable_autoprof=opts.enable_autoprof,
            enable_warm_state=opts.enable_warm_state,
            flash_evict_policy=opts.flash_evict_policy,
            start_gap_s=opts.start_gap_s,
            starvation_timeout_s=opts.starvation_timeout_s,
            max_eval_bs=opts.max_eval_bs,
            allow_multilane_upshift=opts.allow_multilane_upshift,
            enable_rollout=opts.enable_rollout,
            write_failed_json=opts.write_failed_json,
            exclusive_gpu_lock=opts.exclusive_gpu_lock,
            gpu_lock_timeout_s=opts.gpu_lock_timeout_s,
            preempt_gpu_lock=opts.preempt_gpu_lock,
            allow_preempt_gpu_lock=opts.allow_preempt_gpu_lock,
            offline_if_cached=opts.offline_if_cached,
            auto_evict_hf_models=opts.auto_evict_hf_models,
            nogo_check=opts.nogo_check,
        )
        if st.get("deadline_stopped"):
            rc = DEADLINE_EXIT_CODE
        elif st.get("nogo_triggered"):
            rc = NOGO_EXIT_CODE
        elif st.get("disk_full"):
            rc = 3
        elif fails:
            rc = 1
        else:
            rc = 0
        return RunResult(
            done=done,
            fails=fails,
            skipped=list(st.get("skipped") or []),
            disk_full=bool(st.get("disk_full")),
            deadline_stopped=bool(st.get("deadline_stopped")),
            nogo_triggered=bool(st.get("nogo_triggered")),
            nogo=st.get("nogo"),
            nogo_jobs=list(st.get("nogo_jobs") or []),
            wall_s=float(st.get("wall_s") or 0.0),
            rc=rc,
            stats=st,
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
    ap = argparse.ArgumentParser(description="Resource-aware multi-GPU DAG batch scheduler (vr-par v2)")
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
    ap.add_argument("--cpu-cap", type=int, default=0)
    ap.add_argument("--group-cap", action="append", default=[], help="Group cap 'name=N' (repeatable)")
    ap.add_argument("--oom-retries", type=int, default=2)
    ap.add_argument("--disk-warn-gb", type=float, default=4.0)
    ap.add_argument("--disk-abort-gb", type=float, default=1.5)
    ap.add_argument("--vram-gb", type=float, default=None, help="Override total VRAM per GPU (GiB)")
    ap.add_argument("--devices", default="", help="Comma-separated GPU device indices (e.g. '0,1')")
    ap.add_argument("--flash-evict-policy", choices=("retry_solo", "abort"), default="retry_solo")
    ap.add_argument("--max-eval-bs", type=int, default=0, help="Explicit cap on dynamic eval batch size (0=uncapped)")
    ap.add_argument("--start-gap", type=float, default=0.0, help="Stagger seconds between launches on same GPU")
    ap.add_argument("--allow-multilane-upshift", action="store_true")
    ap.add_argument("--no-rollout", action="store_true")
    ap.add_argument("--no-gpu-probe", action="store_true")
    ap.add_argument("--no-cpu-probe", action="store_true")
    ap.add_argument("--no-ram-probe", action="store_true")
    ap.add_argument("--no-hot-eval-bs", action="store_true")
    ap.add_argument("--persist-vram-profile", action="store_true", help="Opt-in cross-run vram_profile.json persistence (default: pure in-memory JIT)")
    ap.add_argument("--persist-perf-profile", action="store_true", help="Opt-in cross-run perf_profile.json persistence (default: off)")
    ap.add_argument("--warm-state", action="store_true", help="Opt-in container warm-state carry-over (default: off)")
    ap.add_argument("--no-warm-state", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--autoprof", action="store_true", help="Attach zero-touch statistical profiler to child jobs")
    ap.add_argument("--preempt", action="store_true", help="Request cooperative GPU preemption of any preemptible holder instead of waiting in queue (default: queue politely)")
    ap.add_argument("--no-allow-preempt", action="store_true", help="Prevent other tasks from preempting this run's GPU lock (default: allow cooperative preemption)")
    ap.add_argument("--dry-run", action="store_true", help="Print DAG makespan estimate without running jobs")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sched = Scheduler(workdir=args.workdir, state_dir=args.state_dir, plugin=args.plugin)
    gpu_ov = (
        [int(x.strip()) for x in str(args.devices).split(",") if x.strip()]
        if str(args.devices or "").strip()
        else None
    )
    opts = SchedOptions(
        log_dir=args.log_dir,
        timeout_s=args.timeout,
        step_timeout_s=args.step_timeout,
        eta_overrun_ratio=args.eta_overrun_ratio,
        budget_ratio=args.budget_ratio,
        reserve_gb=args.reserve_gb,
        ram_reserve_gb=args.ram_reserve_gb,
        max_per_card=args.max_per_card,
        cpu_cap=args.cpu_cap,
        group_caps=_parse_group_caps(args.group_cap),
        oom_retries=args.oom_retries,
        disk_warn_gb=args.disk_warn_gb,
        disk_abort_gb=args.disk_abort_gb,
        total_vram_gb=args.vram_gb,
        gpu_override=gpu_ov,
        flash_evict_policy=args.flash_evict_policy,
        max_eval_bs=args.max_eval_bs,
        start_gap_s=args.start_gap,
        allow_multilane_upshift=args.allow_multilane_upshift,
        enable_rollout=not args.no_rollout,
        no_gpu_probe=args.no_gpu_probe,
        no_cpu_probe=args.no_cpu_probe,
        no_ram_probe=args.no_ram_probe,
        enable_hot_eval_bs=not args.no_hot_eval_bs,
        enable_autoprof=args.autoprof or (os.environ.get("VR_AUTOPROF", "0") == "1"),
        enable_warm_state=bool(args.warm_state) and not bool(args.no_warm_state),
        persist_vram_profile=bool(args.persist_vram_profile),
        persist_perf_profile=bool(args.persist_perf_profile),
        run_id=args.run_id,
        preempt_gpu_lock=(True if args.preempt else None),
        allow_preempt_gpu_lock=(False if args.no_allow_preempt else None),
        dry_run=args.dry_run,
    )
    res = sched.run(args.manifest, opts)
    if args.dry_run:
        print(json.dumps(res.stats, ensure_ascii=False, indent=2))
        return 0
    tag_s = runlog.paint("[vr-par]", "bold_blue")
    fail_seg = f" {runlog.paint(f'fail={len(res.fails)}', 'bold_red')}" if res.fails else ""
    print(
        f"{tag_s} finished: done={len(res.done)}{fail_seg} "
        f"skipped={len(res.skipped)} wall={res.wall_s:.1f}s rc={res.rc}",
        flush=True,
    )
    return res.rc


__all__ = [
    "AdaptiveTaskPlugin",
    "DEADLINE_EXIT_CODE",
    "DefaultTaskPlugin",
    "EvalBatchController",
    "EvalBatchPlugin",
    "FLASH_EVICT_EXIT_CODE",
    "FlexBatchPlugin",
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
