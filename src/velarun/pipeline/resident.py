"""Persistent GPU Resident Chain Runner: zero-cold-start hot task switching + RAII async prefetch.

Executes an ordered sequence of tasks inside a SINGLE long-lived GPU worker process:
  - **Same-model hot switching (~0.0s)**: consecutive tasks sharing `model_id` reuse the live
    model weights, tokenizer, user-populated per-model `extras` caches, and any inference engine
    compiled/fused state (e.g. `celeris` Liger RMSNorm wrappers, piecewise Inductor graphs,
    per-model parity caches) with ZERO model reload or Python process restart.
  - **Cross-stage RAII background prefetching**: uses `AsyncStagePrefetcher` (backed by
    liveness-aware `AsyncAssetPool`) to overlap upcoming model downloads and dataset preparation
    with active GPU execution. Passing a shared `dataset_key` across tasks deduplicates dataset
    loading automatically and evicts each asset immediately after its last consumer releases it.
  - **Zero-leak model teardown & per-task fault isolation**: switching models clears all
    references (`model_unloader`, `gc.collect()`, `clear_cuda()`) before loading the next model;
    exceptions inside a task can be isolated so remaining tasks continue uninterrupted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
import time
import traceback
from typing import Any, Callable, Sequence

from velarun.pipeline.prefetch import AsyncStagePrefetcher, StagePrefetchSpec
from velarun.worker.torch_guard import clear_cuda


@dataclass
class ResidentModelContext:
    """Live per-model state held resident in GPU memory across consecutive same-model tasks."""

    model_id: str
    model: Any
    tokenizer: Any
    meta: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
    local_model_path: str | None = None
    load_s: float = 0.0
    current_assets: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResidentTaskSpec:
    """Declarative specification for one task executed inside `ResidentChainRunner`."""

    name: str
    model_id: str
    run_fn: Callable[[ResidentModelContext, Any], Any]
    done_file: str | Path | None = None
    is_done_fn: Callable[[], bool] | None = None
    dataset_fn: Callable[[], Any] | None = None
    dataset_key: str | None = None
    assets: dict[str, Callable[[], Any]] = field(default_factory=dict)
    min_free_disk_gb: float = 6.0
    disk_probe_dir: str | None = None
    model_download_kwargs: dict[str, Any] = field(default_factory=dict)
    payload: Any = None

    def is_done(self) -> bool:
        if self.is_done_fn is not None and bool(self.is_done_fn()):
            return True
        if self.done_file:
            p = Path(str(self.done_file))
            return p.is_file() and p.stat().st_size > 0
        return False


@dataclass
class ResidentChainSummary:
    """Structured execution report returned by `ResidentChainRunner.run`."""

    completed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    hot_switches: int = 0
    model_loads: int = 0
    elapsed_s: float = 0.0
    prefetch_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "completed": list(self.completed),
            "skipped": list(self.skipped),
            "failed": dict(self.failed),
            "hot_switches": int(self.hot_switches),
            "model_loads": int(self.model_loads),
            "elapsed_s": float(self.elapsed_s),
            "prefetch_stats": dict(self.prefetch_stats),
        }


def _coerce_model_context(
    raw: Any,
    *,
    model_id: str,
    local_model_path: str | None,
    load_s: float,
) -> ResidentModelContext:
    if isinstance(raw, ResidentModelContext):
        if not raw.model_id:
            raw.model_id = model_id
        if raw.local_model_path is None:
            raw.local_model_path = local_model_path
        if raw.load_s <= 0.0:
            raw.load_s = load_s
        return raw
    if isinstance(raw, tuple) and len(raw) >= 2:
        model = raw[0]
        tokenizer = raw[1]
        meta = dict(raw[2]) if len(raw) >= 3 and isinstance(raw[2], dict) else {}
        return ResidentModelContext(
            model_id=model_id,
            model=model,
            tokenizer=tokenizer,
            meta=meta,
            local_model_path=local_model_path,
            load_s=load_s,
        )
    raise TypeError(
        "model_loader must return a ResidentModelContext or a (model, tokenizer[, meta]) tuple; "
        f"got {type(raw).__name__}"
    )


class ResidentChainRunner:
    """Single-process persistent GPU runner with hot-switching and RAII async prefetch."""

    def __init__(
        self,
        *,
        model_loader: Callable[[str, str | None], ResidentModelContext | tuple[Any, ...]],
        model_unloader: Callable[[ResidentModelContext], None] | None = None,
        prefetch_enabled: bool = True,
        prefetch_workers: int = 2,
        max_concurrent_models: int = 1,
        prewarm_pagecache: bool = False,
        prune_completed_models: bool = False,
        model_resolver: Callable[..., str] | None = None,
        can_prefetch_model_fn: Callable[..., tuple[bool, str, dict[str, Any] | None]] | None = None,
        isolate_errors: bool = True,
        clear_cuda_between_tasks: bool = True,
        record_autoprof: bool = True,
        on_task_start: Callable[[ResidentTaskSpec, int, int], None] | None = None,
        on_task_complete: Callable[[ResidentTaskSpec, float], None] | None = None,
        on_task_error: Callable[[ResidentTaskSpec, BaseException, str], None] | None = None,
        log_prefix: str = "[ResidentChain]",
    ) -> None:
        self.model_loader = model_loader
        self.model_unloader = model_unloader
        self.prefetch_enabled = bool(prefetch_enabled)
        self.prefetch_workers = max(1, int(prefetch_workers))
        self.max_concurrent_models = max(1, int(max_concurrent_models))
        self.prewarm_pagecache = bool(prewarm_pagecache)
        self.prune_completed_models = bool(prune_completed_models)
        self.model_resolver = model_resolver
        self.can_prefetch_model_fn = can_prefetch_model_fn
        self.isolate_errors = bool(isolate_errors)
        self.clear_cuda_between_tasks = bool(clear_cuda_between_tasks)
        self.record_autoprof = bool(record_autoprof)
        self.on_task_start = on_task_start
        self.on_task_complete = on_task_complete
        self.on_task_error = on_task_error
        self.log_prefix = str(log_prefix)

    def _unload_context(self, ctx: ResidentModelContext | None) -> None:
        if ctx is None:
            return
        try:
            ctx.current_assets.clear()
            if self.model_unloader is not None:
                self.model_unloader(ctx)
        finally:
            ctx.extras.clear()
            ctx.model = None
            ctx.tokenizer = None
        gc.collect()
        clear_cuda()

    def run(self, tasks: Sequence[ResidentTaskSpec]) -> ResidentChainSummary:
        """Execute all pending tasks in order, hot-switching same-model tasks with zero reload."""
        tasks_all = list(tasks)
        pending: list[ResidentTaskSpec] = []
        skipped: list[str] = []
        for t in tasks_all:
            if t.is_done():
                skipped.append(t.name)
            else:
                pending.append(t)

        if skipped:
            print(
                f"{self.log_prefix} Skipping {len(skipped)} already-completed task(s): {skipped}",
                flush=True,
            )
        if not pending:
            print(f"{self.log_prefix} All planned tasks already complete — exiting cleanly.", flush=True)
            return ResidentChainSummary(skipped=skipped)

        prefetcher = AsyncStagePrefetcher(
            max_workers=self.prefetch_workers,
            max_concurrent_models=self.max_concurrent_models,
            model_resolver=self.model_resolver,
            can_prefetch_model_fn=self.can_prefetch_model_fn,
            enabled=self.prefetch_enabled,
        )
        last_idx_by_model: dict[str, int] = {}
        for pos, t in enumerate(pending):
            last_idx_by_model[t.model_id] = pos

        def _make_model_pruner(done_model_id: str, last_pos: int) -> Callable[[Any], None]:
            future_models = sorted({pending[j].model_id for j in range(last_pos + 1, len(pending))})

            def _prune(_val: Any) -> None:
                try:
                    from velarun.models.download import prune_unused_hf_models

                    prune_unused_hf_models(
                        keep_models=future_models,
                        current_model="",
                        min_free_gb=0.0,
                        tag=f"{self.log_prefix}[prune:{done_model_id}]",
                    )
                except Exception:
                    pass

            return _prune

        stage_specs = []
        for t in pending:
            evict_fns: dict[str, Callable[[Any], None]] = {}
            if self.prune_completed_models and self.prefetch_enabled and t.model_id:
                evict_fns["model"] = _make_model_pruner(t.model_id, last_idx_by_model[t.model_id])
            stage_specs.append(
                StagePrefetchSpec(
                    stage_id=t.name,
                    model_id=t.model_id if self.prefetch_enabled else None,
                    dataset_fn=t.dataset_fn,
                    dataset_key=t.dataset_key,
                    assets=dict(t.assets),
                    evict_fns=evict_fns,
                    min_free_disk_gb=t.min_free_disk_gb,
                    disk_probe_dir=t.disk_probe_dir,
                    prewarm_pagecache=self.prewarm_pagecache,
                    model_download_kwargs=dict(t.model_download_kwargs),
                )
            )
        prefetcher.plan_stages(stage_specs)

        cur_ctx: ResidentModelContext | None = None
        completed: list[str] = []
        failed: dict[str, str] = {}
        task_telemetry: list[dict[str, Any]] = []
        hot_switches = 0
        model_loads = 0
        pf_stats: dict[str, Any] = {}
        t_all0 = time.perf_counter()

        try:
            for idx, task in enumerate(pending, start=1):
                if task.is_done():
                    skipped.append(task.name)
                    continue

                print(
                    f"\n{self.log_prefix} ({idx}/{len(pending)}) Task={task.name} | model={task.model_id}",
                    flush=True,
                )
                if self.on_task_start is not None:
                    self.on_task_start(task, idx, len(pending))

                pf_res = None
                did_hot_switch = False
                task_failed = False
                next_task = pending[idx] if idx < len(pending) else None
                try:
                    pf_res = prefetcher.get(task.name, raise_on_error=False)
                    if pf_res is not None and pf_res.error:
                        print(
                            f"{self.log_prefix}[WARN] Prefetch note for {task.name}: {pf_res.error} "
                            "(falling back to direct load)",
                            flush=True,
                        )

                    if cur_ctx is None or cur_ctx.model_id != task.model_id:
                        if cur_ctx is not None:
                            print(
                                f"{self.log_prefix} Unloading resident model={cur_ctx.model_id} -> switching to {task.model_id}",
                                flush=True,
                            )
                            old_ctx = cur_ctx
                            cur_ctx = None
                            self._unload_context(old_ctx)
                            del old_ctx

                        t_ld0 = time.perf_counter()
                        local_path = (
                            pf_res.model_path if (pf_res is not None and pf_res.model_path) else None
                        )
                        raw_loaded = self.model_loader(task.model_id, local_path)
                        ld_dt = time.perf_counter() - t_ld0
                        cur_ctx = _coerce_model_context(
                            raw_loaded,
                            model_id=task.model_id,
                            local_model_path=local_path,
                            load_s=ld_dt,
                        )
                        model_loads += 1
                        fold_s = float(pf_res.folded_s) if pf_res is not None else 0.0
                        print(
                            f"{self.log_prefix} Loaded resident model={task.model_id} in {ld_dt:.1f}s "
                            f"(src={'local_prefetch' if local_path else 'direct'}, folded_prefetch={fold_s:.1f}s)",
                            flush=True,
                        )
                    else:
                        did_hot_switch = True
                        hot_switches += 1
                        print(
                            f"{self.log_prefix} HOT-SWITCH -> {task.name} on resident model={cur_ctx.model_id} "
                            "(0.0s model reload, live engine caches preserved)",
                            flush=True,
                        )

                    cur_ctx.current_assets = dict(pf_res.assets) if (pf_res is not None and pf_res.assets) else {}
                    t_task0 = time.perf_counter()
                    task.run_fn(cur_ctx, pf_res.dataset if pf_res is not None else None)
                    task_dt = time.perf_counter() - t_task0
                    completed.append(task.name)
                    task_telemetry.append({
                        "task": task.name,
                        "model_id": task.model_id,
                        "status": "ok",
                        "elapsed_s": round(task_dt, 2),
                        "hot_switched": bool(did_hot_switch),
                    })
                    if self.on_task_complete is not None:
                        self.on_task_complete(task, task_dt)
                    print(
                        f"{self.log_prefix} Completed {task.name} in {task_dt:.1f}s",
                        flush=True,
                    )
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    task_failed = True
                    tb_s = traceback.format_exc()
                    failed[task.name] = f"{type(exc).__name__}: {exc}"
                    task_telemetry.append({
                        "task": task.name,
                        "model_id": task.model_id,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    if self.on_task_error is not None:
                        self.on_task_error(task, exc, tb_s)
                    if not self.isolate_errors:
                        raise
                    print(
                        f"{self.log_prefix}[ERROR] Isolated failure in task={task.name}: {exc!r} "
                        f"— continuing remaining tasks!\n{tb_s}",
                        flush=True,
                    )
                finally:
                    if cur_ctx is not None:
                        cur_ctx.current_assets.clear()
                    if pf_res is not None:
                        pf_res.release()
                    # Avoid empty_cache() allocator teardown on healthy same-model hot-switches!
                    switching_model = next_task is None or next_task.model_id != task.model_id
                    if self.clear_cuda_between_tasks and (task_failed or switching_model):
                        clear_cuda()
        finally:
            pf_stats = prefetcher.stats()
            if self.record_autoprof:
                try:
                    from velarun.profiler import autoprof as _vr_prof  # type: ignore[import-not-found]

                    _vr_prof.record_metric("prefetch", pf_stats)
                    _vr_prof.record_metric(
                        "resident_tasks",
                        {
                            "completed": len(completed),
                            "skipped": len(skipped),
                            "failed": len(failed),
                            "model_loads": int(model_loads),
                            "hot_switches": int(hot_switches),
                            "tasks": task_telemetry,
                        },
                    )
                except Exception:
                    pass
            old_ctx = cur_ctx
            cur_ctx = None
            self._unload_context(old_ctx)
            del old_ctx
            prefetcher.close()

        tot_s = time.perf_counter() - t_all0
        print(
            f"\n{self.log_prefix} CHAIN DONE in {tot_s:.1f}s | completed={len(completed)} "
            f"| skipped={len(skipped)} | failed={len(failed)} "
            f"| model_loads={model_loads} | hot_switches={hot_switches}",
            flush=True,
        )
        return ResidentChainSummary(
            completed=completed,
            skipped=skipped,
            failed=failed,
            hot_switches=hot_switches,
            model_loads=model_loads,
            elapsed_s=tot_s,
            prefetch_stats=pf_stats,
        )
