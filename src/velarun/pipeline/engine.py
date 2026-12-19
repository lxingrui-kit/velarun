"""Topological stage-graph pipeline runner with digest caching, verify & retry."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
import time
from typing import Any

from velarun.notify import feishu
from velarun.pipeline.prefetch import AsyncStagePrefetcher, PrefetchResult, StagePrefetchSpec
from velarun.pipeline.stage import Stage


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class StageResult:
    """Outcome of a single stage execution."""

    name: str
    status: str  # "ok" | "cached" | "skipped" | "failed" | "dry_run"
    elapsed_s: float = 0.0
    attempts: int = 0
    error: str = ""
    value: Any = None


@dataclass
class PipelineContext:
    """Shared mutable context passed into every `Stage.fn`, `verify`, and `cache_key`."""

    workdir: str
    state_dir: str
    run_id: str = "run"
    dry_run: bool = False
    notifier: feishu.Notifier | None = None
    data: dict[str, Any] = field(default_factory=dict)
    results: dict[str, StageResult] = field(default_factory=dict)
    prefetched: dict[str, PrefetchResult] = field(default_factory=dict)
    t0: float = field(default_factory=time.time)

    def path(self, *parts: str) -> str:
        return os.path.join(self.workdir, *parts)

    def elapsed_total_s(self) -> float:
        return max(0.0, time.time() - self.t0)


class PipelineError(RuntimeError):
    """Raised when a required pipeline stage fails or the stage DAG is invalid."""


class Pipeline:
    """DAG orchestrator executing `Stage` items with topological ordering & caching."""

    def __init__(
        self,
        stages: list[Stage] | tuple[Stage, ...],
        *,
        name: str = "pipeline",
        workdir: str | None = None,
        state_dir: str | None = None,
        notifier: feishu.Notifier | None = None,
        stamps_file: str | None = None,
    ) -> None:
        self.name = name
        self.workdir = os.path.abspath(workdir or os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
        self.state_dir = os.path.abspath(
            state_dir or os.environ.get("VR_STATE_DIR") or os.path.join(self.workdir, "logs", "runner")
        )
        self.notifier = notifier
        self.stamps_file = os.path.abspath(
            stamps_file or os.path.join(self.state_dir, ".stage_stamps.json")
        )
        self._stages: dict[str, Stage] = {}
        for st in stages:
            if st.name in self._stages:
                raise PipelineError(f"Duplicate stage name: {st.name!r}")
            self._stages[st.name] = st
        self._order = self._topo_sort(list(stages))

    @staticmethod
    def _topo_sort(stages: list[Stage] | tuple[Stage, ...]) -> list[Stage]:
        by_name = {s.name: s for s in stages}
        for s in stages:
            for dep in s.deps:
                if dep not in by_name:
                    raise PipelineError(f"Stage {s.name!r} depends on unknown stage {dep!r}")
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        order: list[Stage] = []

        def visit(nm: str) -> None:
            st = state.get(nm, 0)
            if st == 2:
                return
            if st == 1:
                raise PipelineError(f"Cycle detected in pipeline stages involving {nm!r}")
            state[nm] = 1
            for dep in by_name[nm].deps:
                visit(dep)
            state[nm] = 2
            order.append(by_name[nm])

        for s in stages:
            visit(s.name)
        return order

    def order_names(self) -> list[str]:
        return [s.name for s in self._order]

    def _load_stamps(self) -> dict[str, dict]:
        try:
            with open(self.stamps_file, encoding="utf-8") as f:
                doc = json.load(f)
            return doc if isinstance(doc, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_stamps(self, stamps: dict[str, dict]) -> None:
        os.makedirs(os.path.dirname(self.stamps_file) or ".", exist_ok=True)
        tmp = f"{self.stamps_file}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(stamps, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp, self.stamps_file)

    def _select_stages(
        self,
        *,
        only: set[str] | list[str] | tuple[str, ...] | None = None,
        from_stage: str | None = None,
    ) -> set[str]:
        all_names = [s.name for s in self._order]
        if only:
            wanted = set(only)
            unknown = wanted - set(self._stages)
            if unknown:
                raise PipelineError(f"Unknown stage(s) in only: {sorted(unknown)}")
            return wanted
        if from_stage:
            if from_stage not in self._stages:
                raise PipelineError(f"Unknown stage in from_stage: {from_stage!r}")
            idx = all_names.index(from_stage)
            return set(all_names[idx:])
        return set(all_names)

    def run(
        self,
        *,
        run_id: str | None = None,
        only: set[str] | list[str] | tuple[str, ...] | None = None,
        from_stage: str | None = None,
        dry_run: bool = False,
        force: bool = False,
        data: dict[str, Any] | None = None,
    ) -> dict[str, StageResult]:
        selected = self._select_stages(only=only, from_stage=from_stage)
        rid = run_id or os.environ.get("VR_RUN_ID") or "run"
        ctx = PipelineContext(
            workdir=self.workdir,
            state_dir=self.state_dir,
            run_id=rid,
            dry_run=dry_run,
            notifier=self.notifier,
            data=dict(data or {}),
        )
        if self.notifier is not None:
            try:
                self.notifier.plan([s.notify_label or s.name for s in self._order if s.name in selected])
            except Exception:
                pass

        stamps = self._load_stamps()
        selected_order = [s for s in self._order if s.name in selected]

        def _resolve_prefetch_spec(stage: Stage) -> StagePrefetchSpec | None:
            pf = getattr(stage, "prefetch", None)
            if pf is None:
                return None
            if callable(pf):
                return pf(ctx)
            return pf

        with AsyncStagePrefetcher() as prefetcher:
            planned_specs = [sp for st in selected_order if (sp := _resolve_prefetch_spec(st)) is not None]
            if planned_specs:
                prefetcher.plan_stages(planned_specs)

            for st in self._order:
                if st.name not in selected:
                    ctx.results[st.name] = StageResult(name=st.name, status="skipped")
                    continue

                failed_deps = [
                    d for d in st.deps
                    if d in ctx.results and ctx.results[d].status == "failed"
                ]
                if failed_deps:
                    msg = f"Upstream failed stage(s): {', '.join(failed_deps)}"
                    res = StageResult(name=st.name, status="failed", error=msg)
                    ctx.results[st.name] = res
                    if st.required:
                        raise PipelineError(f"[{self.name}] Stage {st.name!r} aborted: {msg}")
                    continue

                if dry_run:
                    print(f"[pipeline:{self.name}] [dry-run] stage={st.name}", flush=True)
                    ctx.results[st.name] = StageResult(name=st.name, status="dry_run")
                    continue

                cur_key = st.cache_key(ctx) if st.cache_key is not None else None
                if not force and cur_key is not None:
                    prev = stamps.get(st.name) or {}
                    if prev.get("key") == cur_key:
                        verified = True if st.verify is None else bool(st.verify(ctx))
                        if verified:
                            print(f"[pipeline:{self.name}] [cache-hit] {st.name} (key={cur_key})", flush=True)
                            ctx.results[st.name] = StageResult(name=st.name, status="cached")
                            continue

                # Acquire RAII handles for current stage's prefetched assets; release on stage finish
                cur_pf_spec = _resolve_prefetch_spec(st)
                cur_pf_res: PrefetchResult | None = None
                if cur_pf_spec is not None:
                    cur_pf_res = prefetcher.get(cur_pf_spec.stage_id, spec=cur_pf_spec)
                    ctx.prefetched[st.name] = cur_pf_res

                t0 = time.time()
                max_tries = max(1, int(st.retry) + 1)
                last_err = ""
                val = None
                ok = False
                attempts = 0
                try:
                    for attempt in range(1, max_tries + 1):
                        attempts = attempt
                        try:
                            val = st.fn(ctx)
                            if st.verify is not None and not st.verify(ctx):
                                raise PipelineError(f"verify() returned False for stage {st.name!r}")
                            ok = True
                            break
                        except Exception as exc:
                            last_err = f"{type(exc).__name__}: {exc}"
                            print(
                                f"[pipeline:{self.name}] stage={st.name} attempt {attempt}/{max_tries} failed: {last_err}",
                                flush=True,
                            )
                finally:
                    # RAII release: immediately evicts assets with 0 remaining future references and
                    # unblocks space-constrained upcoming model/dataset prefetches!
                    if cur_pf_res is not None:
                        cur_pf_res.release()

                elapsed = time.time() - t0
                if ok:
                    res = StageResult(
                        name=st.name,
                        status="ok",
                        elapsed_s=elapsed,
                        attempts=attempts,
                        value=val,
                    )
                    ctx.results[st.name] = res
                    if cur_key is not None:
                        stamps[st.name] = {"key": cur_key, "ts": _now()}
                        self._save_stamps(stamps)
                    if st.stamp_file:
                        sf = st.stamp_file if os.path.isabs(st.stamp_file) else ctx.path(st.stamp_file)
                        os.makedirs(os.path.dirname(sf) or ".", exist_ok=True)
                        with open(sf, "w", encoding="utf-8") as f:
                            json.dump({"stage": st.name, "key": cur_key, "ts": _now()}, f)
                    if self.notifier is not None:
                        try:
                            self.notifier.stage(
                                st.notify_label or st.name,
                                elapsed,
                                total_s=ctx.elapsed_total_s(),
                                run_id=rid,
                            )
                        except Exception:
                            pass
                else:
                    res = StageResult(
                        name=st.name,
                        status="failed",
                        elapsed_s=elapsed,
                        attempts=attempts,
                        error=last_err,
                    )
                    ctx.results[st.name] = res
                    if self.notifier is not None:
                        try:
                            self.notifier.fail(
                                st.notify_label or st.name,
                                detail=last_err,
                                total_s=ctx.elapsed_total_s(),
                                run_id=rid,
                            )
                        except Exception:
                            pass
                    if st.required:
                        raise PipelineError(f"[{self.name}] Stage {st.name!r} failed: {last_err}")

        return ctx.results
