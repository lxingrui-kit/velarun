"""Native single-process resident coalescing bridge for `velarun.scheduler`.

Closes the control-plane gap between declarative `Job(entry="pkg.mod:fn", resident_group=mid)`
and `velarun.pipeline.ResidentChainRunner`:
  - Coalesces same-`(resident_group, loader, fixed_batch)` GPU jobs into cycle-free convex
    resident waves (zero-copy single-process weight sharing, 0.0s hot-switching).
  - Guarantees DAG acyclicity via incremental convex-set contraction on the live graph:
    external barriers (`A(M) -> ext -> B(M)`) and cross-group inversions
    (`a1(M1) -> b1(M2)`, `b2(M2) -> a2(M1)`) split into separate waves automatically.
  - Reuses 100% of `ResidentChainRunner`, L2 `TaskSandbox`, `ResidentModelContext`,
    `EvalBatchClient`, and `[ResidentWorker]` stdout telemetry markers (zero duplicated logic).
  - Detects duplicate-weight black-box CLI jobs (`not j.entry`) for Glass-Box startup hints.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

from velarun._primitives import atomic_write_json
from velarun.scheduler.manifest import Job


def normalize_model_key(raw: str | None) -> str | None:
    """Normalize a model ID / path into canonical `'org/model'` (or `'model'`) lowercase key."""
    if not raw:
        return None
    cleaned = str(raw).strip().rstrip("/\\").replace("\\", "/")
    if not cleaned:
        return None
    parts = [p for p in cleaned.split("/") if p]
    if not parts:
        return None
    return "/".join(parts[-2:]).lower() if len(parts) >= 2 else parts[0].lower()


def resolve_job_model_key(job: Job, plugin: Any | None = None) -> str | None:
    """Resolve canonical model key for `job` across CLI flags, `resident_group`, `payload`, and `attrs`."""
    if plugin is not None and hasattr(plugin, "model_key") and job.cmd:
        mk = plugin.model_key(job.cmd)
        if mk:
            return mk
    if job.resident_group:
        return normalize_model_key(job.resident_group)
    if isinstance(job.payload, dict):
        raw_p = job.payload.get("model_id") or job.payload.get("model")
        if raw_p:
            return normalize_model_key(str(raw_p))
    raw_a = job.attrs.get("model_id") or job.attrs.get("model") or job.attrs.get("resident_group")
    if raw_a:
        return normalize_model_key(str(raw_a))
    return None


@dataclass(frozen=True)
class CoalescedGroup:
    """Metadata for one Scheduler-managed resident bridge wave."""

    synthetic_name: str
    model_id: str
    loader: str
    member_names: tuple[str, ...]
    spec_path: str
    report_path: str


@dataclass
class CoalesceResult:
    """Result of coalescing declarative `Job(entry=...)` entries onto a DAG."""

    jobs: list[Job]
    edges: dict[str, set[str]]
    rank_edges: dict[str, set[str]]
    groups_by_synth: dict[str, CoalescedGroup] = field(default_factory=dict)
    member_to_synth: dict[str, str] = field(default_factory=dict)
    orig_jobs_by_name: dict[str, Job] = field(default_factory=dict)
    duplicate_cli_groups: dict[str, list[str]] = field(default_factory=dict)
    coalesced_member_count: int = 0
    coalesced_wave_count: int = 0


def _format_cmd(argv: Sequence[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(list(argv))
    return shlex.join(list(argv))


def _slugify(raw: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "").strip()).strip("._-")
    return (slug or "model")[:max_len]


def _compute_reach(
    nodes: Sequence[str],
    preds: dict[str, set[str]],
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, int]] | None:
    """Return `(ancestors, descendants, topo_pos)` for DAG `(nodes, preds)`, or `None` if cyclic."""
    node_set = set(nodes)
    succs: dict[str, set[str]] = {n: set() for n in nodes}
    indeg: dict[str, int] = {n: 0 for n in nodes}
    for u in nodes:
        for p in preds.get(u, ()):
            if p in node_set and p != u:
                succs[p].add(u)
                indeg[u] += 1

    q = deque(n for n in nodes if indeg[n] == 0)
    topo: list[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in sorted(succs[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    if len(topo) != len(nodes):
        return None

    topo_pos = {n: i for i, n in enumerate(topo)}
    anc: dict[str, set[str]] = {n: set() for n in nodes}
    for u in topo:
        a = anc[u]
        for p in preds.get(u, ()):
            if p in node_set and p != u:
                a.add(p)
                a.update(anc[p])

    desc: dict[str, set[str]] = {n: set() for n in nodes}
    for u in reversed(topo):
        d = desc[u]
        for v in succs[u]:
            d.add(v)
            d.update(desc[v])

    return anc, desc, topo_pos


def _contract_wave_in_graph(
    nodes: list[str],
    preds: dict[str, set[str]],
    wave_names: Sequence[str],
    synth_name: str,
) -> tuple[list[str], dict[str, set[str]]]:
    """Contract convex subset `wave_names` into `synth_name` in `(nodes, preds)`."""
    wset = set(wave_names)
    first_pos = min(nodes.index(nm) for nm in wave_names)
    new_nodes: list[str] = []
    inserted = False
    for idx, nm in enumerate(nodes):
        if nm in wset:
            if idx == first_pos and not inserted:
                new_nodes.append(synth_name)
                inserted = True
            continue
        new_nodes.append(nm)
    if not inserted:
        new_nodes.append(synth_name)

    synth_preds: set[str] = set()
    for nm in wave_names:
        for p in preds.get(nm, ()):
            if p not in wset:
                synth_preds.add(p)

    new_preds: dict[str, set[str]] = {}
    for nm in new_nodes:
        if nm == synth_name:
            new_preds[synth_name] = synth_preds
        else:
            remapped = set()
            for p in preds.get(nm, ()):
                remapped.add(synth_name if p in wset else p)
            remapped.discard(nm)
            new_preds[nm] = remapped
    return new_nodes, new_preds


def _unique_synth_name(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    idx = 2
    while f"{base}_w{idx}" in used:
        idx += 1
    cand = f"{base}_w{idx}"
    used.add(cand)
    return cand


def _resolve_entry_model_id(job: Job) -> str:
    if job.resident_group.strip():
        return job.resident_group.strip()
    if isinstance(job.payload, dict):
        for k in ("model_id", "model"):
            v = str(job.payload.get(k) or "").strip()
            if v:
                return v
    for k in ("model_id", "model"):
        v = str(job.attrs.get(k) or "").strip()
        if v:
            return v
    return ""


def coalesce_resident_jobs(
    job_list: Sequence[Job],
    *,
    edges: dict[str, set[str]],
    log_dir: str,
    root: str,
    plugin: Any | None = None,
    write_specs: bool = True,
) -> CoalesceResult:
    """Coalesce declarative `Job(entry=..., resident_group=...)` tasks into cycle-free resident waves.

    Also inventories duplicate-weight black-box CLI jobs (`not j.entry`) sharing the same
    `resident_group` or model key for Glass-Box startup diagnostics.
    """
    orig_jobs = list(job_list)
    orig_by_name = {j.name: j for j in orig_jobs}
    manifest_idx = {j.name: i for i, j in enumerate(orig_jobs)}

    # 1. Detect duplicate-weight black-box CLI jobs (non-CPU, no `entry` / `stream_entry`)
    cli_groups: dict[str, list[str]] = {}
    cli_display_label: dict[str, str] = {}
    for j in orig_jobs:
        if j.cpu or j.entry or j.stream_entry:
            continue
        raw_lbl = j.resident_group.strip() or (resolve_job_model_key(j, plugin) or "")
        norm_k = normalize_model_key(raw_lbl)
        if not norm_k:
            continue
        cli_groups.setdefault(norm_k, []).append(j.name)
        cli_display_label.setdefault(norm_k, raw_lbl)
    dup_cli = {
        cli_display_label[k]: names
        for k, names in cli_groups.items()
        if len(names) >= 2
    }

    # 2. Identify declarative `entry=` / `stream_entry=` GPU jobs
    entry_jobs = [j for j in orig_jobs if (not j.cpu) and (bool(j.entry) or bool(j.stream_entry))]
    if not entry_jobs:
        return CoalesceResult(
            jobs=orig_jobs,
            edges={nm: set(edges.get(nm, ())) for nm in orig_by_name},
            rank_edges={nm: set(edges.get(nm, ())) for nm in orig_by_name},
            orig_jobs_by_name=orig_by_name,
            duplicate_cli_groups=dup_cli,
        )

    # Group declarative GPU jobs by `(model_key_or_solo, loader, fixed_batch)`
    grouped_entries: dict[tuple[str, str, bool], list[Job]] = {}
    group_model_display: dict[tuple[str, str, bool], str] = {}
    for j in entry_jobs:
        raw_mid = _resolve_entry_model_id(j)
        norm_mid = normalize_model_key(raw_mid) if raw_mid else ""
        g_key = (norm_mid if norm_mid else f"__solo__:{j.name}", j.loader.strip(), bool(j.fixed_batch))
        grouped_entries.setdefault(g_key, []).append(j)
        group_model_display.setdefault(g_key, raw_mid or f"__solo__:{j.name}")

    # Maintain live contracted DAG so multi-group contractions remain provably 100% cycle-free
    live_nodes: list[str] = [j.name for j in orig_jobs]
    live_preds: dict[str, set[str]] = {j.name: set(edges.get(j.name, ())) for j in orig_jobs}
    used_names: set[str] = set(orig_by_name.keys())

    # `(synth_name, model_id, loader, wave_jobs)`
    planned_waves: list[tuple[str, str, str, list[Job]]] = []

    for g_key, members in grouped_entries.items():
        model_id = group_model_display[g_key]
        loader_spec = g_key[1]
        if len(members) == 1:
            planned_waves.append((members[0].name, model_id, loader_spec, [members[0]]))
            continue

        reach = _compute_reach(live_nodes, live_preds)
        if reach is None:
            # Original DAG is already cyclic; never merge across cycles.
            for m in members:
                planned_waves.append((m.name, model_id, loader_spec, [m]))
            continue

        anc, desc, topo_pos = reach
        ordered_members = sorted(members, key=lambda j: (topo_pos[j.name], manifest_idx[j.name]))
        cur_wave: list[Job] = [ordered_members[0]]
        cur_set: set[str] = {ordered_members[0].name}
        cur_desc: set[str] = set(desc[ordered_members[0].name])

        def _finalize_wave(w_jobs: list[Job]) -> None:
            nonlocal live_nodes, live_preds, anc, desc, topo_pos
            if len(w_jobs) == 1:
                planned_waves.append((w_jobs[0].name, model_id, loader_spec, list(w_jobs)))
                return
            slug = _slugify(model_id.split("/")[-1] if "/" in model_id else model_id)
            sname = _unique_synth_name(f"resident_{slug}", used_names)
            planned_waves.append((sname, model_id, loader_spec, list(w_jobs)))
            live_nodes, live_preds = _contract_wave_in_graph(
                live_nodes, live_preds, [j.name for j in w_jobs], sname
            )
            new_reach = _compute_reach(live_nodes, live_preds)
            if new_reach is not None:
                anc, desc, topo_pos = new_reach

        for cand in ordered_members[1:]:
            ext_desc = cur_desc - cur_set - {cand.name}
            # Convexity condition in live DAG: no external node lies strictly between `cur_wave` and `cand`.
            can_merge = not (anc[cand.name] & ext_desc) and not (desc[cand.name] & cur_set)
            if can_merge:
                cur_wave.append(cand)
                cur_set.add(cand.name)
                cur_desc |= desc[cand.name]
            else:
                _finalize_wave(cur_wave)
                cur_wave = [cand]
                cur_set = {cand.name}
                cur_desc = set(desc[cand.name])

        _finalize_wave(cur_wave)

    # 3. Materialize spec files and synthetic `Job` instances
    spec_dir = os.path.join(log_dir, ".resident_specs")
    if write_specs:
        os.makedirs(spec_dir, exist_ok=True)

    groups_by_synth: dict[str, CoalescedGroup] = {}
    member_to_synth: dict[str, str] = {}
    synth_jobs_by_first_member: dict[str, Job] = {}
    coalesced_member_count = 0
    coalesced_wave_count = 0

    for synth_name, model_id, loader_spec, w_jobs in planned_waves:
        w_names = tuple(j.name for j in w_jobs)
        w_set = set(w_names)
        if len(w_jobs) >= 2:
            coalesced_member_count += len(w_jobs)
            coalesced_wave_count += 1
        for m_nm in w_names:
            member_to_synth[m_nm] = synth_name

        safe_fn = _slugify(synth_name, max_len=64)
        spec_path = os.path.join(spec_dir, f"{safe_fn}.json")
        report_path = os.path.join(spec_dir, f"{safe_fn}.result.json")

        # External `wait` paths exclude files produced by earlier members inside this same wave.
        internal_outs = {j.out.replace("\\", "/") for j in w_jobs if j.out}
        ext_waits: list[str] = []
        for j in w_jobs:
            for wp in j.wait:
                norm_wp = wp.replace("\\", "/")
                if norm_wp not in internal_outs and norm_wp not in ext_waits:
                    ext_waits.append(norm_wp)

        # Preserve internal topological dependencies so `resident_bridge` skips dependents on isolated failure.
        spec_tasks: list[dict[str, Any]] = []
        for j in w_jobs:
            int_after = sorted(d for d in edges.get(j.name, ()) if d in w_set and d != j.name)
            spec_tasks.append({
                "name": j.name,
                "entry": j.entry,
                "stream_entry": j.stream_entry,
                "payload": dict(j.payload or {}),
                "done": list(j.done),
                "out": j.out,
                "group": j.group,
                "nogo_scope": j.nogo_scope,
                "internal_after": int_after,
            })

        spec_doc: dict[str, Any] = {
            "synthetic_name": synth_name,
            "model_id": model_id,
            "loader": loader_spec,
            "workdir": root,
            "report_path": report_path,
            "tasks": spec_tasks,
        }
        if write_specs:
            if os.path.isfile(report_path):
                try:
                    os.remove(report_path)
                except OSError:
                    pass
            atomic_write_json(spec_path, spec_doc, indent=2)

        cmd = _format_cmd([sys.executable, "-u", "-m", "velarun.scheduler._resident_worker", "--spec", spec_path])
        distinct_groups = [g for g in dict.fromkeys(j.group for j in w_jobs if j.group)]
        distinct_mpc = [int(j.mpc) for j in w_jobs if j.mpc is not None and int(j.mpc) > 0]
        synth_attrs = {
            "resident_bridge": "1",
            "resident_members": ",".join(w_names),
        }
        if model_id and not model_id.startswith("__solo__:"):
            synth_attrs["model_id"] = model_id
            synth_attrs["resident_group"] = model_id
        if all(j.fixed_batch for j in w_jobs):
            synth_attrs["fixed_batch"] = "1"

        synth_job = Job(
            name=synth_name,
            cmd=cmd,
            vram_gb=max(float(j.vram_gb) for j in w_jobs),
            wait=ext_waits,
            after=sorted({d for j in w_jobs for d in edges.get(j.name, ()) if d not in w_set}),
            cpu=False,
            exclusive=any(j.exclusive for j in w_jobs),
            fixed_batch=all(j.fixed_batch for j in w_jobs),
            host_ram_gb=max(float(j.host_ram_gb) for j in w_jobs),
            out="",
            done=[],  # Member-level `done` verification is performed per member on completion.
            group=distinct_groups[0] if len(distinct_groups) == 1 else "",
            resident_group="" if model_id.startswith("__solo__:") else model_id,
            mpc=min(distinct_mpc) if distinct_mpc else None,
            nogo_scope=w_jobs[0].nogo_scope if len({j.nogo_scope for j in w_jobs}) == 1 else "",
            attrs=synth_attrs,
        )
        groups_by_synth[synth_name] = CoalescedGroup(
            synthetic_name=synth_name,
            model_id=model_id,
            loader=loader_spec,
            member_names=w_names,
            spec_path=spec_path,
            report_path=report_path,
        )
        first_member = min(w_jobs, key=lambda j: manifest_idx[j.name]).name
        synth_jobs_by_first_member[first_member] = synth_job

    # Build final ordered job list preserving original manifest order
    final_jobs: list[Job] = []
    emitted_synths: set[str] = set()
    for j in orig_jobs:
        if j.name in member_to_synth:
            if j.name in synth_jobs_by_first_member:
                sj = synth_jobs_by_first_member[j.name]
                if sj.name not in emitted_synths:
                    final_jobs.append(sj)
                    emitted_synths.add(sj.name)
            continue
        final_jobs.append(j)

    # Runtime edges: synthetic waves wait on external upstream member/job names;
    # external jobs keep exact upstream member names so partial isolated failures preserve healthy branches!
    runtime_edges: dict[str, set[str]] = {}
    rank_edges: dict[str, set[str]] = {}
    for j in final_jobs:
        if j.name in groups_by_synth:
            grp = groups_by_synth[j.name]
            w_set = set(grp.member_names)
            raw_deps = {d for m_nm in grp.member_names for d in edges.get(m_nm, ()) if d not in w_set}
            runtime_edges[j.name] = set(raw_deps)
            rank_edges[j.name] = {member_to_synth.get(d, d) for d in raw_deps} - {j.name}
        else:
            raw_deps = set(edges.get(j.name, ()))
            runtime_edges[j.name] = set(raw_deps)
            rank_edges[j.name] = {member_to_synth.get(d, d) for d in raw_deps} - {j.name}

    return CoalesceResult(
        jobs=final_jobs,
        edges=runtime_edges,
        rank_edges=rank_edges,
        groups_by_synth=groups_by_synth,
        member_to_synth=member_to_synth,
        orig_jobs_by_name=orig_by_name,
        duplicate_cli_groups=dup_cli,
        coalesced_member_count=coalesced_member_count,
        coalesced_wave_count=coalesced_wave_count,
    )


def _resolve_callable(spec: str) -> Callable[..., Any]:
    raw = str(spec or "").strip()
    if ":" not in raw:
        raise ValueError(f"Expected callable spec 'pkg.module:attr', got {spec!r}")
    mod_name, attr_path = raw.split(":", 1)
    mod = importlib.import_module(mod_name.strip())
    obj: Any = mod
    for part in attr_path.strip().split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Callable spec {spec!r} resolved to non-callable {type(obj).__name__}")
    return obj


def _invoke_task_entry(fn: Callable[..., Any], ctx: Any, payload: dict[str, Any]) -> Any:
    """Invoke task entrypoint supporting `(ctx, payload)`, `(payload, ctx)`, `(ctx,)`, or `(payload,)`."""
    if hasattr(ctx, "task_scratch") and isinstance(ctx.task_scratch, dict):
        ctx.task_scratch["payload"] = payload
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(ctx, payload)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(params) == 0:
        has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_pos:
            return fn(ctx, payload)
        if has_var_kw:
            return fn(ctx=ctx, payload=payload)
        return fn()
    if len(params) == 1:
        p0 = params[0].name.lower()
        if p0 in ("payload", "spec", "cfg", "config", "args", "task_payload"):
            return fn(payload)
        return fn(ctx)
    p0 = params[0].name.lower()
    p1 = params[1].name.lower()
    if p0 in ("payload", "spec", "cfg", "config", "args", "task_payload") and p1 in (
        "ctx",
        "context",
        "resident_ctx",
        "model_ctx",
    ):
        return fn(payload, ctx)
    return fn(ctx, payload)


def default_hf_loader(model_id: str, local_path: str | None = None) -> Any:
    """Built-in HF loader auto-selecting VLM (`AutoModelForImageTextToText`) vs `AutoModelForCausalLM`."""
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from velarun.pipeline.resident import ResidentModelContext

    src = str(local_path or model_id)
    cfg = transformers.AutoConfig.from_pretrained(src, trust_remote_code=True)
    archs = [str(a) for a in (getattr(cfg, "architectures", None) or ())]
    is_vlm = bool(
        getattr(cfg, "vision_config", None) is not None
        or any(("ImageTextToText" in a or "ConditionalGeneration" in a or "VL" in a) for a in archs)
    )
    use_cuda = bool(torch.cuda.is_available())
    dtype = torch.bfloat16 if use_cuda else torch.float32
    load_kw: dict[str, Any] = {"trust_remote_code": True}
    if use_cuda:
        load_kw["device_map"] = "cuda"

    def _load_model(cls: Any) -> Any:
        try:
            return cls.from_pretrained(src, dtype=dtype, **load_kw)
        except TypeError:
            return cls.from_pretrained(src, torch_dtype=dtype, **load_kw)

    if is_vlm and hasattr(transformers, "AutoModelForImageTextToText"):
        model = _load_model(transformers.AutoModelForImageTextToText)
        tok_or_proc = transformers.AutoProcessor.from_pretrained(src, trust_remote_code=True)
    else:
        model = _load_model(transformers.AutoModelForCausalLM)
        tok_or_proc = transformers.AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    if hasattr(model, "eval"):
        model.eval()
    return ResidentModelContext(
        model_id=model_id,
        model=model,
        tokenizer=tok_or_proc,
        local_model_path=local_path,
    )


def _all_done_files_present(done_files: Sequence[str], workdir: str) -> bool:
    if not done_files:
        return False
    for rel in done_files:
        p = Path(rel) if os.path.isabs(rel) else Path(workdir) / rel
        try:
            if not p.exists() or (p.is_file() and p.stat().st_size <= 0):
                return False
        except OSError:
            return False
    return True


def _stream_builder_needs_ctx(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(params) >= 2:
        return True
    if len(params) == 1:
        return params[0].name.lower() in ("ctx", "context", "resident_ctx", "model_ctx")
    return False


def _invoke_stream_builder(fn: Callable[..., Any], payload: dict[str, Any], ctx: Any | None = None) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(payload) if ctx is None else fn(ctx, payload)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(params) == 0:
        return fn()
    if len(params) == 1:
        p0 = params[0].name.lower()
        if p0 in ("ctx", "context", "resident_ctx", "model_ctx"):
            return fn(ctx)
        return fn(payload)
    p0 = params[0].name.lower()
    if p0 in ("payload", "spec", "cfg", "config", "args", "task_payload"):
        return fn(payload, ctx)
    return fn(ctx, payload)


def _run_spec(spec_path: str) -> int:
    from velarun.pipeline.eval_runner import StreamTaskSpec, run_celeris_fused_stream
    from velarun.pipeline.resident import (
        ResidentChainRunner,
        ResidentTaskSpec,
        TaintedWorkerExit,
        _coerce_model_context,
    )
    from velarun.scheduler.prewarm_barrier import PREWARM_ABORT_EXIT_CODE, await_gpu_turn
    from velarun.worker.batch_client import EvalBatchClient
    from velarun.worker.ipc_schema import EVAL_BS_CTRL_ENV

    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)

    workdir = str(spec.get("workdir") or os.getcwd())
    if workdir and workdir not in sys.path:
        sys.path.insert(0, workdir)
    if os.path.isdir(workdir):
        os.chdir(workdir)

    synth_name = str(spec.get("synthetic_name") or "")
    model_id = str(spec.get("model_id") or "")
    loader_spec = str(spec.get("loader") or "").strip()
    report_path = str(spec.get("report_path") or "")
    tasks_raw = list(spec.get("tasks") or ())

    # Phase 0 (Zero-VRAM CPU/IO prewarm): resolve callables, prefetch HF files + PageCache, prep CPU streams!
    loader_fn = _resolve_callable(loader_spec) if loader_spec else default_hf_loader
    resolved_entries: dict[str, Callable[..., Any]] = {}
    resolved_streams: dict[str, Callable[..., Any]] = {}
    prebuilt_streams: dict[str, StreamTaskSpec] = {}
    for t_doc in tasks_raw:
        t_nm = str(t_doc["name"])
        ep = str(t_doc.get("entry") or "").strip()
        sp = str(t_doc.get("stream_entry") or "").strip()
        if ep:
            resolved_entries[t_nm] = _resolve_callable(ep)
        if sp:
            sfn = _resolve_callable(sp)
            resolved_streams[t_nm] = sfn
            if not _stream_builder_needs_ctx(sfn):
                t_done = list(t_doc.get("done") or ())
                if not _all_done_files_present(t_done, workdir):
                    built = _invoke_stream_builder(sfn, dict(t_doc.get("payload") or {}), ctx=None)
                    if isinstance(built, StreamTaskSpec):
                        prebuilt_streams[t_nm] = built

    env_pf = os.environ.get("VR_RESIDENT_PREFETCH", "").strip().lower()
    if env_pf in ("0", "false", "no", "off"):
        prefetch_enabled = False
    elif env_pf in ("1", "true", "yes", "on"):
        prefetch_enabled = True
    else:
        prefetch_enabled = (not bool(loader_spec)) and (not model_id.startswith("__solo__:"))

    prefetched_local_path: str | None = None
    if prefetch_enabled and model_id and not model_id.startswith("__solo__:"):
        try:
            from velarun.models.download import resolve_model_path
            from velarun.pipeline.prefetch import prewarm_safetensors_pagecache

            prefetched_local_path = resolve_model_path(model_id)
            if prefetched_local_path:
                prewarm_safetensors_pagecache(prefetched_local_path)
        except Exception:
            prefetched_local_path = None

    # Zero-VRAM Tail-Overlap Barrier: wait here until Scheduler frees GPU 100% and signals "go"!
    if not await_gpu_turn(label=synth_name or model_id):
        return PREWARM_ABORT_EXIT_CODE

    batch_ctl = (
        EvalBatchClient(initial_batch_size=1, tag="[ResidentWorker]")
        if os.environ.get(EVAL_BS_CTRL_ENV, "").strip()
        else None
    )

    completed_records: list[dict[str, Any]] = []
    skipped_done: list[str] = []
    skipped_upstream: list[str] = []
    failed_map: dict[str, str] = {}
    failed_or_skipped_internal: set[str] = set()

    def _write_report(*, model_loads: int = 0, hot_switches: int = 0, taint_recycles: int = 0, fused_streams: int = 0) -> None:
        if not report_path:
            return
        try:
            atomic_write_json(
                report_path,
                {
                    "synthetic_name": synth_name,
                    "model_id": model_id,
                    "completed": completed_records,
                    "skipped_done": skipped_done,
                    "skipped_upstream": skipped_upstream,
                    "failed": failed_map,
                    "model_loads": int(model_loads),
                    "hot_switches": int(hot_switches),
                    "taint_recycles": int(taint_recycles),
                    "fused_streams": int(fused_streams),
                },
                indent=2,
            )
        except OSError:
            pass

    # Fast Path: All tasks in this resident wave are `stream_entry` with no internal DAG barriers ->
    # fuse ALL of them into ONE continuous `run_celeris_fused_stream()` batch (ZERO tail waste!).
    all_pure_streams = bool(tasks_raw) and all(
        bool(t.get("stream_entry")) and not bool(t.get("entry")) and not bool(t.get("internal_after"))
        for t in tasks_raw
    )
    if all_pure_streams:
        pending_stream_docs: list[dict[str, Any]] = []
        for t_doc in tasks_raw:
            t_nm = str(t_doc["name"])
            if _all_done_files_present(list(t_doc.get("done") or ()), workdir):
                skipped_done.append(t_nm)
            else:
                pending_stream_docs.append(t_doc)
        if not pending_stream_docs:
            _write_report(model_loads=0, fused_streams=0)
            return 0

        t_f0 = time.perf_counter()
        raw_loaded = loader_fn(model_id, prefetched_local_path)
        ld_s = time.perf_counter() - t_f0
        ctx = _coerce_model_context(raw_loaded, model_id=model_id, local_model_path=prefetched_local_path, load_s=ld_s)
        if batch_ctl is not None and isinstance(ctx.extras, dict):
            ctx.extras["eval_batch_client"] = batch_ctl

        stream_specs: list[StreamTaskSpec] = []
        doc_by_spec_name: dict[str, str] = {}
        try:
            for t_doc in pending_stream_docs:
                t_nm = str(t_doc["name"])
                sp_obj = prebuilt_streams.get(t_nm)
                if sp_obj is None:
                    sfn = resolved_streams[t_nm]
                    sp_obj = _invoke_stream_builder(sfn, dict(t_doc.get("payload") or {}), ctx=ctx)
                if not isinstance(sp_obj, StreamTaskSpec):
                    raise TypeError(
                        f"stream_entry for task {t_nm!r} must return StreamTaskSpec, got {type(sp_obj).__name__}"
                    )
                stream_specs.append(sp_obj)
                doc_by_spec_name[sp_obj.name] = t_nm

            names_disp = "+".join(s.name for s in stream_specs)
            print(
                f"\n[ResidentWorker] (1/{len(stream_specs)}) Task={names_disp} | model={model_id} [FUSED-STREAM]",
                flush=True,
            )
            t_run0 = time.perf_counter()
            run_celeris_fused_stream(
                stream_specs,
                model=ctx.model,
                tokenizer=ctx.tokenizer,
                engine=ctx.engine,
                batch_ctl=batch_ctl,
                phase=synth_name or names_disp,
            )
            tot_run_s = time.perf_counter() - t_run0
            per_s = round(tot_run_s / max(1, len(stream_specs)), 3)
            for sp_obj in stream_specs:
                completed_records.append({"name": doc_by_spec_name[sp_obj.name], "elapsed_s": per_s})
            _write_report(model_loads=1, hot_switches=max(0, len(stream_specs) - 1), fused_streams=len(stream_specs))
            return 0
        except BaseException as exc:
            err_s = f"{type(exc).__name__}: {exc}"
            for t_doc in pending_stream_docs:
                t_nm = str(t_doc["name"])
                if not any(c["name"] == t_nm for c in completed_records):
                    failed_map[t_nm] = err_s
            _write_report(model_loads=1, fused_streams=len(stream_specs))
            raise
        finally:
            try:
                ctx.close_engine()
            except Exception:
                pass
            ctx.model = None
            ctx.tokenizer = None
            try:
                from velarun.worker.torch_guard import clear_cuda

                clear_cuda(release_workspaces=True)
            except Exception:
                pass

    resident_specs: list[ResidentTaskSpec] = []
    for t_doc in tasks_raw:
        t_name = str(t_doc["name"])
        t_entry = str(t_doc.get("entry") or "")
        t_stream = str(t_doc.get("stream_entry") or "")
        t_payload = dict(t_doc.get("payload") or {})
        t_done = list(t_doc.get("done") or ())
        t_int_after = list(t_doc.get("internal_after") or ())

        def _make_is_done(df: list[str]) -> Callable[[], bool] | None:
            if not df:
                return None
            return lambda _df=df: _all_done_files_present(_df, workdir)

        def _make_run_fn(
            nm: str, ep: str, sp: str, pl: dict[str, Any], int_deps: list[str]
        ) -> Callable[[Any, Any], Any]:
            def _run(ctx: Any, _dataset: Any) -> Any:
                blocked_by = [d for d in int_deps if d in failed_or_skipped_internal]
                if blocked_by:
                    skipped_upstream.append(nm)
                    failed_or_skipped_internal.add(nm)
                    print(
                        f"[ResidentWorker] Skipping {nm}: upstream member(s) {blocked_by} failed/skipped",
                        flush=True,
                    )
                    return None
                if batch_ctl is not None and hasattr(ctx, "extras") and isinstance(ctx.extras, dict):
                    ctx.extras["eval_batch_client"] = batch_ctl
                if sp and not ep:
                    sp_obj = prebuilt_streams.get(nm) or _invoke_stream_builder(resolved_streams[nm], pl, ctx=ctx)
                    return run_celeris_fused_stream(
                        [sp_obj],
                        model=ctx.model,
                        tokenizer=ctx.tokenizer,
                        engine=ctx.engine,
                        batch_ctl=batch_ctl,
                        phase=nm,
                    )
                fn = resolved_entries.get(nm) or _resolve_callable(ep)
                return _invoke_task_entry(fn, ctx, pl)

            return _run

        resident_specs.append(
            ResidentTaskSpec(
                name=t_name,
                model_id=model_id,
                run_fn=_make_run_fn(t_name, t_entry, t_stream, t_payload, t_int_after),
                is_done_fn=_make_is_done(t_done),
                payload=t_payload,
            )
        )

    def _on_complete(task: ResidentTaskSpec, dt_s: float) -> None:
        if task.name in skipped_upstream:
            return
        completed_records.append({"name": task.name, "elapsed_s": round(float(dt_s), 3)})

    def _on_error(task: ResidentTaskSpec, exc: BaseException, _tb: str) -> None:
        failed_map[task.name] = f"{type(exc).__name__}: {exc}"
        failed_or_skipped_internal.add(task.name)

    def _loader_with_prefetched(mid: str, lp: str | None = None) -> Any:
        return loader_fn(mid, lp or prefetched_local_path)

    runner = ResidentChainRunner(
        model_loader=_loader_with_prefetched,
        prefetch_enabled=(prefetch_enabled and prefetched_local_path is None),
        isolate_errors=True,
        batch_ctl=batch_ctl,
        on_task_complete=_on_complete,
        on_task_error=_on_error,
        log_prefix="[ResidentWorker]",
    )

    try:
        summary = runner.run(resident_specs)
    except TaintedWorkerExit as exc:
        _write_report(taint_recycles=1)
        return int(exc.code)

    skipped_done.extend(summary.skipped)
    for ab_nm in summary.aborted:
        if ab_nm not in skipped_upstream:
            skipped_upstream.append(ab_nm)
    for k, v in summary.failed.items():
        failed_map.setdefault(k, v)
    _write_report(
        model_loads=summary.model_loads,
        hot_switches=summary.hot_switches,
        taint_recycles=summary.taint_recycles,
    )

    if failed_map:
        print(
            f"[ResidentWorker] ResidentWorker had isolated failure(s): {sorted(failed_map.keys())}",
            flush=True,
        )
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VelaRun native single-process resident bridge worker")
    ap.add_argument("--spec", required=True, help="Path to resident wave JSON spec")
    args = ap.parse_args(list(argv) if argv is not None else None)
    return _run_spec(args.spec)


if __name__ == "__main__":
    raise SystemExit(main())
