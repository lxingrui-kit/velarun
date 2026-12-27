"""L1 Zero-Trust Process-Per-Model-Group Isolated Orchestrator.

Guarantees OS-level hard isolation across different models AND across tainted/RAM-pressured
workers while keeping 0.0s same-model hot-switching and background model download + Linux
OS Page Cache prewarming:

  - **Zero-CUDA Parent Process**: The parent orchestrator never initializes CUDA. It owns:
      1. Pending-task filtering & model-group ordering (`order_policy="smallest_first" | "keep"`).
      2. Background `AsyncAssetPool` downloading upcoming models + `posix_fadvise` OS Page Cache
         prewarming (100% kernel-reclaimable; survives child process exit with zero glibc bloat).
      3. Disk cache pruning after a model group finishes cleanly (`prune_completed_models=True`).
      4. Live Host-RAM watchdog monitoring `host_avail_ram_gb()` while each child runs.
  - **Fresh OS Subprocess Per Model Group**: Each `model_id` group runs in its own isolated OS
    process (with POSIX `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=524288`, private auto-deleted
    `VR_WORKER_TMPDIR`, and `VR_ZERO_TRUST_TAINT_EXIT=1`).
      - **Within one model group**: the child runs `ResidentChainRunner` for all tasks sharing
        `model_id` -> **0.0s same-model hot-switch** when tasks exit clean!
      - **Across different models**: when Group 1 finishes, its OS process exits -> kernel
        deterministically reclaims 100% of GPU VRAM, CUDA context, cuBLAS/Triton workspaces,
        glibc heap, Python modules, and `/tmp` scratch in `<0.5s`. Zero residual leak can ever
        cross a model boundary!
      - **On Taint (`rc=88`) or Host-RAM Pressure (`rc=89`)**: the poisoned child exits cleanly
        and the parent immediately respawns a fresh OS child for the remaining pending tasks in
        the SAME model group (with zero-progress guard against infinite respawn loops).
      - **Native `velarun.Scheduler` Integration**: automatically forwards inherited
        `VR_SCHED_PID`, `VR_SCHED_TOKEN`, `VR_EVAL_BS_CTRL`, `VR_EVAL_BS_ACK`, and
        `VR_SCHED_HANDSHAKE` into each child so `EvalBatchClient` + hot-upshift continue seamlessly.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Literal, Sequence

from velarun.logging import runlog as _rl
from velarun.pipeline.isolation import TAINTED_RECYCLE_EXIT_CODE, TaintedWorkerExit
from velarun.pipeline.prefetch import AssetSpec, AsyncAssetPool
from velarun.pipeline.resident import estimate_model_size_gb
from velarun.worker.io import atomic_write_json

RAM_PRESSURE_RECYCLE_EXIT_CODE = 89


def _host_avail_ram_gb() -> float | None:
    try:
        from velarun.scheduler.gpu import host_avail_ram_gb

        return host_avail_ram_gb()
    except Exception:
        return None


def _kill_proc_tree(proc: subprocess.Popen[Any]) -> None:
    from velarun.scheduler.gpu import _kill_proc_tree as _sched_kill_proc_tree

    _sched_kill_proc_tree(proc)


def _atomic_print(msg: str) -> None:
    _rl.atomic_print(msg)


def _safe_slug(text: str, *, max_len: int = 32) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("._-")
    if not s:
        s = "group"
    return s[:max_len]


@dataclass
class IsolatedTaskSpec:
    """Declarative specification for one task managed by `IsolatedModelGroupRunner`."""

    name: str
    model_id: str
    done_file: str | os.PathLike[str] | None = None
    is_done_fn: Callable[[], bool] | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    min_free_disk_gb: float = 6.0
    disk_probe_dir: str | None = None
    model_download_kwargs: dict[str, Any] = field(default_factory=dict)

    def is_done(self) -> bool:
        if self.is_done_fn is not None:
            try:
                return bool(self.is_done_fn())
            except Exception:
                return False
        if self.done_file is not None:
            try:
                p = Path(self.done_file)
                return p.is_file() and p.stat().st_size > 0
            except OSError:
                return False
        return False

    def to_spec_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model_id": self.model_id,
            "done_file": (str(self.done_file) if self.done_file is not None else None),
            "payload": dict(self.payload),
        }


@dataclass
class IsolatedGroupResult:
    """Execution outcome for one isolated `model_id` group."""

    model_id: str
    task_names: list[str]
    completed_tasks: list[str] = field(default_factory=list)
    failed_tasks: list[str] = field(default_factory=list)
    spawns: int = 0
    child_pids: list[int] = field(default_factory=list)
    taint_recycles: int = 0
    ram_recycles: int = 0
    final_returncode: int = 0
    elapsed_s: float = 0.0
    error: str | None = None


@dataclass
class IsolatedChainSummary:
    """Aggregate summary across all isolated model groups."""

    completed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    model_groups_run: int = 0
    process_spawns: int = 0
    taint_recycles: int = 0
    ram_recycles: int = 0
    elapsed_s: float = 0.0
    groups: list[IsolatedGroupResult] = field(default_factory=list)
    prefetch_stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failed


def _group_and_order_tasks(
    tasks: Sequence[IsolatedTaskSpec],
    *,
    order_policy: Literal["keep", "smallest_first"] = "smallest_first",
) -> list[tuple[str, list[IsolatedTaskSpec]]]:
    """Group pending tasks by `model_id` (preserving intra-group order) and order groups."""
    groups: dict[str, list[IsolatedTaskSpec]] = {}
    first_idx: dict[str, int] = {}
    for idx, t in enumerate(tasks):
        if t.model_id not in groups:
            groups[t.model_id] = []
            first_idx[t.model_id] = idx
        groups[t.model_id].append(t)

    mids = list(groups.keys())
    if order_policy == "smallest_first":
        def _sort_key(mid: str) -> tuple[float, int]:
            est = estimate_model_size_gb(mid)
            return (est if est is not None else float("inf"), first_idx[mid])

        mids.sort(key=_sort_key)
    return [(mid, groups[mid]) for mid in mids]


def _resolve_entrypoint(spec: str) -> Callable[..., Any]:
    """Import a callable specified as `'pkg.module:func_name'`."""
    raw = str(spec or "").strip()
    if ":" not in raw:
        raise ValueError(f"worker_entrypoint must be 'module:func', got {spec!r}")
    mod_name, attr_path = raw.split(":", 1)
    mod = importlib.import_module(mod_name.strip())
    obj: Any = mod
    for part in attr_path.strip().split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"worker_entrypoint {spec!r} resolved to non-callable {type(obj).__name__}")
    return obj


def _invoke_entrypoint(fn: Callable[..., Any], spec_data: dict[str, Any]) -> Any:
    """Call `fn` flexibly supporting `(model_id, tasks, local_model_path, ...)` or `(spec_dict,)`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(spec_data)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    kw_pool = {
        "model_id": spec_data.get("model_id"),
        "tasks": spec_data.get("tasks", []),
        "local_model_path": spec_data.get("local_model_path"),
        "group_index": spec_data.get("group_index", 0),
        "attempt": spec_data.get("attempt", 1),
        "extra": spec_data.get("extra", {}),
        "spec": spec_data,
    }
    if len(params) == 1 and not has_var_kw and params[0].name in ("spec", "spec_data", "plan", "group_spec"):
        return fn(spec_data)
    if has_var_kw:
        return fn(
            model_id=kw_pool["model_id"],
            tasks=kw_pool["tasks"],
            local_model_path=kw_pool["local_model_path"],
            group_index=kw_pool["group_index"],
            attempt=kw_pool["attempt"],
            extra=kw_pool["extra"],
        )
    accepted: dict[str, Any] = {}
    for p in params:
        if p.name in kw_pool:
            accepted[p.name] = kw_pool[p.name]
    if accepted:
        return fn(**accepted)
    return fn(spec_data)


class IsolatedModelGroupRunner:
    """L1 Zero-Trust orchestrator spawning one fresh OS worker subprocess per `model_id` group."""

    def __init__(
        self,
        *,
        worker_entrypoint: str | None = None,
        worker_cmd_builder: Callable[
            [str, list[IsolatedTaskSpec], str | None, str], Sequence[str] | str
        ] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        base_env: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
        order_policy: Literal["keep", "smallest_first"] = "smallest_first",
        prefetch_models: bool = True,
        prewarm_pagecache: bool = True,
        defer_next_model_until_active: bool = True,
        prefetch_resume_delay_s: float = 3.0,
        prune_completed_models: bool = False,
        isolate_worker_tmpdir: bool = True,
        tmpdir_root: str | os.PathLike[str] | None = None,
        fail_fast: bool = False,
        max_recycles_per_group: int = 8,
        max_zero_progress_recycles: int = 2,
        ram_warn_gb: float = 5.0,
        ram_recycle_gb: float = 3.0,
        ram_poll_interval_s: float = 2.0,
        child_timeout_s: float = 0.0,
        model_resolver: Callable[..., str] | None = None,
        can_prefetch_model_fn: Callable[..., tuple[bool, str, dict[str, Any] | None]] | None = None,
        ram_probe: Callable[[], float | None] | None = None,
        label: str = "IsolatedRunner",
    ) -> None:
        if bool(worker_entrypoint) == bool(worker_cmd_builder):
            raise ValueError("Specify exactly one of `worker_entrypoint` or `worker_cmd_builder`")
        if order_policy not in ("keep", "smallest_first"):
            raise ValueError(f"order_policy must be 'keep' or 'smallest_first', got {order_policy!r}")
        self.worker_entrypoint = worker_entrypoint
        self.worker_cmd_builder = worker_cmd_builder
        self.cwd = str(cwd) if cwd is not None else None
        self.base_env = dict(base_env) if base_env is not None else None
        self.extra = dict(extra) if extra is not None else {}
        self.order_policy: Literal["keep", "smallest_first"] = order_policy
        self.prefetch_models = bool(prefetch_models)
        self.prewarm_pagecache = bool(prewarm_pagecache)
        self.defer_next_model_until_active = bool(defer_next_model_until_active)
        self.prefetch_resume_delay_s = max(0.0, float(prefetch_resume_delay_s))
        self.prune_completed_models = bool(prune_completed_models)
        self.isolate_worker_tmpdir = bool(isolate_worker_tmpdir)
        self.tmpdir_root = str(tmpdir_root) if tmpdir_root is not None else None
        self.fail_fast = bool(fail_fast)
        self.max_recycles_per_group = max(0, int(max_recycles_per_group))
        self.max_zero_progress_recycles = max(1, int(max_zero_progress_recycles))
        self.ram_warn_gb = max(0.0, float(ram_warn_gb))
        self.ram_recycle_gb = max(0.0, float(ram_recycle_gb))
        self.ram_poll_interval_s = max(0.05, float(ram_poll_interval_s))
        self.child_timeout_s = max(0.0, float(child_timeout_s))
        self._model_resolver = model_resolver
        self._can_prefetch_model_fn = can_prefetch_model_fn
        self._ram_probe = ram_probe or _host_avail_ram_gb
        self.label = str(label or "IsolatedRunner")

    def _build_child_env(
        self,
        *,
        model_id: str,
        local_model_path: str | None,
        group_idx: int,
        attempt: int,
        worker_tmpdir: str | None,
        task_offset: int = 0,
        task_total: int = 0,
    ) -> dict[str, str]:
        env = dict(os.environ if self.base_env is None else self.base_env)
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        env.setdefault("VR_DOWNLOAD_PROGRESS", "0")
        env.setdefault("SAFETENSORS_FAST_GPU", "1")
        env.setdefault("USE_HUB_KERNELS", "0")
        if os.name == "posix" and env.get("VR_DISABLE_MALLOC_HYGIENE", "0").strip() != "1":
            env.setdefault("MALLOC_ARENA_MAX", "2")
            env.setdefault("MALLOC_MMAP_THRESHOLD_", "524288")
        # Tell ResidentChainRunner inside the child to exit cleanly with rc=88 on taint!
        env["VR_ZERO_TRUST_TAINT_EXIT"] = "1"
        env["VR_ISOLATED_MODEL_GROUP"] = str(model_id)
        if task_total > 0:
            env["VR_CHAIN_TASK_OFFSET"] = str(max(0, int(task_offset)))
            env["VR_CHAIN_TASK_TOTAL"] = str(int(task_total))
        else:
            env.pop("VR_CHAIN_TASK_OFFSET", None)
            env.pop("VR_CHAIN_TASK_TOTAL", None)
        if local_model_path:
            env["VR_LOCAL_MODEL_PATH"] = str(local_model_path)
        else:
            env.pop("VR_LOCAL_MODEL_PATH", None)
        if worker_tmpdir:
            td = os.path.abspath(worker_tmpdir)
            os.makedirs(td, exist_ok=True)
            env["TMPDIR"] = td
            env["TEMP"] = td
            env["TMP"] = td
            env["VR_WORKER_TMPDIR"] = td
        # Give each child its own AutoProf output path if parent inherited VR_AUTOPROF=1
        # so children never race on the parent's .prof.json!
        if env.get("VR_AUTOPROF", "0") == "1" and env.get("VR_AUTOPROF_OUT"):
            base_out = Path(env["VR_AUTOPROF_OUT"])
            stem = base_out.name
            if stem.endswith(".prof.json"):
                stem = stem[: -len(".prof.json")]
            else:
                stem = base_out.stem
            child_prof = base_out.parent / f"{stem}_g{group_idx}_{_safe_slug(model_id, max_len=24)}_a{attempt}.prof.json"
            env["VR_AUTOPROF_OUT"] = str(child_prof)
            env.pop("VR_AUTOPROF_OWNER_PID", None)
        return env

    def _spawn_and_wait_child(
        self,
        *,
        cmd: Sequence[str] | str,
        env: dict[str, str],
        on_active_signal: Callable[[], None] | None = None,
    ) -> tuple[int, int, bool]:
        """Spawn isolated child process, stream stdout/stderr, monitor Host RAM.

        Returns `(returncode, child_pid, triggered_ram_recycle)`.
        """
        use_shell = isinstance(cmd, str)
        popen_kw: dict[str, Any] = {
            "shell": use_shell,
            "cwd": self.cwd,
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "posix":
            popen_kw["start_new_session"] = True

        proc = subprocess.Popen(cmd, **popen_kw)
        child_pid = int(proc.pid or 0)
        active_fired = threading.Event()
        ram_recycled = False
        low_ram_streak = 0
        warned_ram = False
        t0 = time.monotonic()

        def _fire_active() -> None:
            if not active_fired.is_set():
                active_fired.set()
                if on_active_signal is not None:
                    try:
                        on_active_signal()
                    except Exception:
                        pass

        def _stream_output() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    try:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                    except Exception:
                        pass
                    if not active_fired.is_set() and (
                        "[celeris] plan" in line
                        or "[step-hb]" in line
                        or "[ResidentWorker] Loaded" in line
                    ):
                        _fire_active()
            except Exception:
                pass

        rt = threading.Thread(target=_stream_output, daemon=True)
        rt.start()

        next_ram_poll = t0 + self.ram_poll_interval_s
        while proc.poll() is None:
            now_m = time.monotonic()
            if (
                not active_fired.is_set()
                and self.prefetch_resume_delay_s >= 0.0
                and (now_m - t0) >= self.prefetch_resume_delay_s
            ):
                _fire_active()

            if self.child_timeout_s > 0.0 and (now_m - t0) > self.child_timeout_s:
                _atomic_print(
                    f"[{self.label}] Child pid={child_pid} exceeded timeout {self.child_timeout_s:.0f}s; terminating."
                )
                _kill_proc_tree(proc)
                rt.join(timeout=5.0)
                return 124, child_pid, False

            if self.ram_recycle_gb > 0.0 and now_m >= next_ram_poll:
                next_ram_poll = now_m + self.ram_poll_interval_s
                avail = self._ram_probe()
                if avail is not None:
                    if avail < self.ram_warn_gb and not warned_ram:
                        warned_ram = True
                        ch_rss_s = ""
                        try:
                            from velarun.scheduler.gpu import proc_tree_rss_gb as _pt_rss

                            _cr = _pt_rss(child_pid) if (os.name == "posix" and child_pid > 0) else 0.0
                            if _cr > 0.0:
                                ch_rss_s = f" child_rss={_cr:.2f}G"
                        except Exception:
                            pass
                        _atomic_print(
                            f"[ALERT][HOST_RAM_LOW] {self.label}: avail_ram={avail:.2f}G "
                            f"< warn={self.ram_warn_gb:.1f}G while child pid={child_pid} active{ch_rss_s}"
                        )
                    if avail < self.ram_recycle_gb:
                        low_ram_streak += 1
                        if low_ram_streak >= 2:
                            ram_recycled = True
                            ch_rss_s = ""
                            try:
                                from velarun.scheduler.gpu import proc_tree_rss_gb as _pt_rss

                                _cr = _pt_rss(child_pid) if (os.name == "posix" and child_pid > 0) else 0.0
                                if _cr > 0.0:
                                    ch_rss_s = f" (child_rss={_cr:.2f}G)"
                            except Exception:
                                pass
                            _atomic_print(
                                f"[ALERT][HOST_RAM_RECYCLE] {self.label}: avail_ram={avail:.2f}G "
                                f"< recycle={self.ram_recycle_gb:.1f}G (2 checks){ch_rss_s}; recycling child pid={child_pid} "
                                f"cleanly before OOM-kill (rc={RAM_PRESSURE_RECYCLE_EXIT_CODE})"
                            )
                            _kill_proc_tree(proc)
                            break
                    else:
                        low_ram_streak = 0

            wait_step = min(0.25, self.ram_poll_interval_s)
            try:
                proc.wait(timeout=wait_step)
                break
            except subprocess.TimeoutExpired:
                pass

        rt.join(timeout=5.0)
        rc = RAM_PRESSURE_RECYCLE_EXIT_CODE if ram_recycled else int(proc.returncode if proc.returncode is not None else 1)
        return rc, child_pid, ram_recycled

    def run(self, tasks: Sequence[IsolatedTaskSpec]) -> IsolatedChainSummary:
        """Execute all pending tasks grouped by `model_id`, one fresh OS process per group."""
        t_start = time.monotonic()
        summary = IsolatedChainSummary()
        pending: list[IsolatedTaskSpec] = []

        # Parent process runs zero CUDA; permanently mark any inherited AutoProf sampler as a
        # non-GPU orchestrator so waiting on isolated GPU child subprocesses never triggers
        # spurious parent PYTHON_OVERHEAD / IO_OR_WAIT_STALL / DOMINANT_HOTSPOT alerts
        # (each GPU child process gets its own independent GPU AutoProf sampler!).
        try:
            from velarun.profiler.autoprof import _get_active_sampler

            _parent_sampler = _get_active_sampler()
            if _parent_sampler is not None:
                _parent_sampler.is_gpu = False
                _parent_sampler._is_orchestrator = True
        except Exception:
            pass

        return self._run_body(tasks, summary=summary, t_start=t_start, pending=pending)

    def _run_body(
        self,
        tasks: Sequence[IsolatedTaskSpec],
        *,
        summary: IsolatedChainSummary,
        t_start: float,
        pending: list[IsolatedTaskSpec],
    ) -> IsolatedChainSummary:

        for t in tasks:
            if t.is_done():
                summary.skipped.append(t.name)
            else:
                pending.append(t)

        if not pending:
            summary.elapsed_s = round(time.monotonic() - t_start, 3)
            _atomic_print(f"[{self.label}] All {len(tasks)} task(s) already completed; nothing to run.")
            return summary

        groups = _group_and_order_tasks(pending, order_policy=self.order_policy)
        ordered_mids = [mid for mid, _ in groups]
        _atomic_print(
            f"[{self.label}] Zero-Trust plan: {len(pending)} pending task(s) across "
            f"{len(groups)} isolated model group(s) (skipped={len(summary.skipped)}, order={self.order_policy})"
        )

        # Parent-owned AsyncAssetPool: downloads models + warms Linux Page Cache + optional disk prune!
        pool: AsyncAssetPool | None = None
        failed_models: set[str] = set()
        if self.prefetch_models:
            pool = AsyncAssetPool(
                max_workers=2,
                lookahead=2,
                max_concurrent_models=1,
                model_resolver=self._model_resolver,
                can_prefetch_model_fn=self._can_prefetch_model_fn,
                enabled=True,
            )
            plan_keys: list[list[str]] = []
            for idx, (mid, grp_tasks) in enumerate(groups):
                mk = f"model:{mid}"
                t0 = grp_tasks[0]
                evict_fn: Callable[[Any], None] | None = None
                if self.prune_completed_models:
                    keep_after = tuple(ordered_mids[idx + 1 :])

                    def _make_pruner(done_mid: str, keep_models: tuple[str, ...]) -> Callable[[Any], None]:
                        def _prune(_val: Any) -> None:
                            if done_mid in failed_models:
                                _atomic_print(
                                    f"[{self.label}][prune:{done_mid}] Skipped disk prune because a task using this model failed"
                                )
                                return
                            try:
                                from velarun.models.download import prune_unused_hf_models

                                protected = sorted(set(keep_models) | set(failed_models))
                                prune_unused_hf_models(
                                    keep_models=protected,
                                    current_model="",
                                    min_free_gb=0.0,
                                    tag=f"[{self.label}][prune:{done_mid}]",
                                )
                            except Exception:
                                pass

                        return _prune

                    evict_fn = _make_pruner(mid, keep_after)

                pool.register(
                    AssetSpec(
                        key=mk,
                        kind="model",
                        model_id=mid,
                        evict_fn=evict_fn,
                        min_free_disk_gb=t0.min_free_disk_gb,
                        disk_probe_dir=t0.disk_probe_dir,
                        prewarm_pagecache=self.prewarm_pagecache,
                        model_download_kwargs=dict(t0.model_download_kwargs),
                    )
                )
                plan_keys.append([mk])

            if self.defer_next_model_until_active and len(groups) > 1:
                pool.pause_model_prefetch(allow_keys={f"model:{groups[0][0]}"})
            pool.plan(plan_keys)

        try:
            for grp_idx, (mid, grp_tasks) in enumerate(groups):
                t_grp0 = time.monotonic()
                gres = IsolatedGroupResult(
                    model_id=mid,
                    task_names=[t.name for t in grp_tasks],
                )
                summary.groups.append(gres)
                summary.model_groups_run += 1

                # Re-check pending tasks for this group before acquiring/spawning
                rem_tasks = [t for t in grp_tasks if not t.is_done()]
                if not rem_tasks:
                    gres.completed_tasks = [t.name for t in grp_tasks]
                    gres.elapsed_s = round(time.monotonic() - t_grp0, 3)
                    continue

                model_handle = None
                local_model_path: str | None = None
                try:
                    if pool is not None:
                        model_handle = pool.acquire(f"model:{mid}")
                        local_model_path = str(model_handle.value) if model_handle.value else None

                    recycles = 0
                    zero_progress = 0
                    attempt = 0

                    while rem_tasks:
                        attempt += 1
                        summary.process_spawns += 1
                        gres.spawns += 1

                        # Allocate private per-attempt workspace & TMPDIR (auto-cleaned on child exit!)
                        base_tmp = self.tmpdir_root or tempfile.gettempdir()
                        os.makedirs(base_tmp, exist_ok=True)
                        attempt_dir = tempfile.mkdtemp(
                            prefix=f"vr_iso_{_safe_slug(mid, max_len=16)}_a{attempt}_{secrets.token_hex(3)}_",
                            dir=base_tmp,
                        )
                        worker_tmpdir = (
                            os.path.join(attempt_dir, "tmp") if self.isolate_worker_tmpdir else None
                        )
                        spec_path = os.path.join(attempt_dir, "group_spec.json")
                        spec_payload = {
                            "model_id": mid,
                            "local_model_path": local_model_path,
                            "group_index": grp_idx,
                            "attempt": attempt,
                            "worker_entrypoint": self.worker_entrypoint,
                            "tasks": [t.to_spec_dict() for t in rem_tasks],
                            "extra": self.extra,
                        }
                        atomic_write_json(spec_path, spec_payload)

                        done_before_attempt = len(summary.completed) + len(summary.failed)
                        child_env = self._build_child_env(
                            model_id=mid,
                            local_model_path=local_model_path,
                            group_idx=grp_idx,
                            attempt=attempt,
                            worker_tmpdir=worker_tmpdir,
                            task_offset=done_before_attempt,
                            task_total=len(pending),
                        )

                        if self.worker_cmd_builder is not None:
                            cmd = self.worker_cmd_builder(mid, list(rem_tasks), local_model_path, spec_path)
                        else:
                            cmd = [
                                sys.executable,
                                "-u",
                                "-m",
                                "velarun.pipeline._isolated_main",
                                "--group-spec",
                                spec_path,
                            ]

                        def _on_active() -> None:
                            if pool is not None and grp_idx == 0 and self.defer_next_model_until_active:
                                pool.resume_model_prefetch()

                        _atomic_print(
                            f"[{self.label}] Group ({grp_idx + 1}/{len(groups)}) model={mid} "
                            f"attempt={attempt} pending={len(rem_tasks)}/{len(grp_tasks)} -> spawning isolated worker"
                        )
                        try:
                            rc, child_pid, ram_rec = self._spawn_and_wait_child(
                                cmd=cmd,
                                env=child_env,
                                on_active_signal=_on_active,
                            )
                        finally:
                            shutil.rmtree(attempt_dir, ignore_errors=True)
                            ack_p = str(child_env.get("VR_EVAL_BS_ACK") or "").strip()
                            if ack_p:
                                try:
                                    if os.path.exists(ack_p):
                                        os.remove(ack_p)
                                except OSError:
                                    pass

                        if child_pid > 0:
                            gres.child_pids.append(child_pid)
                        gres.final_returncode = rc

                        # Check which tasks completed during this child's lifetime
                        prev_names = [t.name for t in rem_tasks]
                        newly_done: list[IsolatedTaskSpec] = []
                        still_pending: list[IsolatedTaskSpec] = []
                        for t in rem_tasks:
                            if t.is_done():
                                newly_done.append(t)
                            else:
                                still_pending.append(t)

                        for t in newly_done:
                            if t.name not in gres.completed_tasks:
                                gres.completed_tasks.append(t.name)
                            if t.name not in summary.completed:
                                summary.completed.append(t.name)

                        # Clean exit (rc == 0)
                        if rc == 0:
                            # If tasks don't define done_file/is_done_fn, rc==0 means all remaining succeeded!
                            for t in still_pending:
                                if t.done_file is None and t.is_done_fn is None:
                                    if t.name not in gres.completed_tasks:
                                        gres.completed_tasks.append(t.name)
                                    if t.name not in summary.completed:
                                        summary.completed.append(t.name)
                                else:
                                    gres.failed_tasks.append(t.name)
                                    summary.failed[t.name] = "child exited rc=0 without producing done artifact"
                            rem_tasks = []
                            break

                        # Structured Zero-Trust Taint or Host-RAM Recycle (rc == 88 or 89)
                        if rc in (TAINTED_RECYCLE_EXIT_CODE, RAM_PRESSURE_RECYCLE_EXIT_CODE):
                            if rc == TAINTED_RECYCLE_EXIT_CODE:
                                gres.taint_recycles += 1
                                summary.taint_recycles += 1
                            else:
                                gres.ram_recycles += 1
                                summary.ram_recycles += 1

                            if not still_pending:
                                # All tasks actually finished right before post-task taint exit -> group complete!
                                gres.final_returncode = 0
                                rem_tasks = []
                                break

                            made_progress = len(newly_done) > 0
                            if made_progress:
                                zero_progress = 0
                            else:
                                zero_progress += 1
                            recycles += 1

                            if (
                                recycles <= self.max_recycles_per_group
                                and zero_progress < self.max_zero_progress_recycles
                            ):
                                reason = "taint" if rc == TAINTED_RECYCLE_EXIT_CODE else "host-RAM"
                                _atomic_print(
                                    f"[{self.label}] Recycled isolated worker for {mid} ({reason}, rc={rc}; "
                                    f"completed={len(newly_done)}, remaining={len(still_pending)}, "
                                    f"recycle={recycles}/{self.max_recycles_per_group}) -> respawning clean process"
                                )
                                rem_tasks = still_pending
                                continue

                            err_msg = (
                                f"recycle cap reached for {mid} (rc={rc}, recycles={recycles}, "
                                f"zero_progress={zero_progress}, remaining={[t.name for t in still_pending]})"
                            )
                            gres.error = err_msg
                            for t in still_pending:
                                gres.failed_tasks.append(t.name)
                                summary.failed[t.name] = err_msg
                            rem_tasks = []
                            break

                        # Non-zero unexpected failure
                        err_msg = f"isolated child exited with rc={rc} (pending={prev_names})"
                        gres.error = err_msg
                        for t in still_pending:
                            gres.failed_tasks.append(t.name)
                            summary.failed[t.name] = err_msg
                        rem_tasks = []
                        break

                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    gres.error = err_msg
                    for t in grp_tasks:
                        if t.name not in gres.completed_tasks and t.name not in summary.failed:
                            gres.failed_tasks.append(t.name)
                            summary.failed[t.name] = err_msg
                    if self.fail_fast:
                        raise
                finally:
                    if gres.failed_tasks or gres.error:
                        failed_models.add(mid)
                    if pool is not None and grp_idx == 0 and self.defer_next_model_until_active:
                        # Ensure model prefetch always resumes even if group 0 failed early
                        pool.resume_model_prefetch()
                    if model_handle is not None:
                        model_handle.release()
                    gres.elapsed_s = round(time.monotonic() - t_grp0, 3)

                if self.fail_fast and gres.failed_tasks:
                    break
        finally:
            if pool is not None:
                summary.prefetch_stats = pool.stats()
                pool.close()

        summary.elapsed_s = round(time.monotonic() - t_start, 3)
        try:
            from velarun.profiler.autoprof import record_metric

            record_metric(
                "isolated_runner",
                {
                    "model_groups": summary.model_groups_run,
                    "spawns": summary.process_spawns,
                    "taint_recycles": summary.taint_recycles,
                    "ram_recycles": summary.ram_recycles,
                    "completed": len(summary.completed),
                    "failed": len(summary.failed),
                },
            )
        except Exception:
            pass
        _atomic_print(
            f"[{self.label}] DONE in {summary.elapsed_s:.1f}s | groups={summary.model_groups_run} "
            f"| spawns={summary.process_spawns} | completed={len(summary.completed)} "
            f"| skipped={len(summary.skipped)} | failed={len(summary.failed)} "
            f"| taint_recycles={summary.taint_recycles} | ram_recycles={summary.ram_recycles}"
        )
        return summary


def _main(argv: Sequence[str] | None = None) -> int:
    """Child-process CLI entrypoint for `IsolatedModelGroupRunner(worker_entrypoint='mod:fn')`."""
    ap = argparse.ArgumentParser(description="VelaRun L1 Isolated Model-Group Worker Entrypoint")
    ap.add_argument("--group-spec", required=True, help="Path to JSON group specification written by parent")
    args = ap.parse_args(list(argv) if argv is not None else None)

    with open(args.group_spec, encoding="utf-8") as fh:
        spec_data = json.load(fh)

    ep = str(spec_data.get("worker_entrypoint") or "").strip()
    if not ep:
        print("[IsolatedWorker] Missing 'worker_entrypoint' in group spec.", file=sys.stderr, flush=True)
        return 2

    fn = _resolve_entrypoint(ep)
    try:
        res = _invoke_entrypoint(fn, spec_data)
    except TaintedWorkerExit:
        return TAINTED_RECYCLE_EXIT_CODE
    if isinstance(res, int):
        return int(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
