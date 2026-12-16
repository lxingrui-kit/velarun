"""Pluggable live-status dashboard renderer for cloud runs (GPU, active pool, autoprof, log tail)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import glob
import json
import os
import re
import subprocess
import time
from typing import Any, Callable, Pattern

from velarun.worker.io import atomic_write_json, atomic_write_text

DEFAULT_PROGRESS_RE = re.compile(r"^\[(?:train|eval|sft|grpo|step|bench)\b")


def tail_lines(path: str, max_bytes: int = 65536) -> list[str]:
    """Read only the trailing `max_bytes` of a potentially large log file."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            fh.seek(max(0, size - max_bytes))
            data = fh.read()
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]
    return lines


def _short(text: str, n: int = 180) -> str:
    s = str(text or "").strip()
    return s if len(s) <= n else s[: n - 1] + "..."


def _fmt_age(sec: float | int) -> str:
    s = int(sec)
    if s < 90:
        return f"{s}s"
    if s < 5400:
        return f"{s // 60}min"
    return f"{s / 3600:.1f}h"


def gpu_summary() -> str:
    """Query `nvidia-smi` for GPU utilization and memory; returns '' if unavailable."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return ""
    if not out:
        return ""
    try:
        util, used, total = [x.strip() for x in out[0].split(",")]
        return f"util={util}% mem={float(used) / 1024:.1f}/{float(total) / 1024:.1f}GB"
    except ValueError:
        return ""


def read_active_pool(log_root: str, run_id: str | None = None) -> dict[str, Any] | None:
    if not run_id:
        return None
    p = os.path.join(log_root, str(run_id), ".active_jobs.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def read_job_prof(run_dir: str, name: str) -> tuple[str, str]:
    p = os.path.join(run_dir, f"{name}.prof.json")
    if not os.path.isfile(p):
        return "", ""
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return "", ""
        compact = _short(str(data.get("compact_line") or "").strip(), 110)
        anomalies = data.get("anomalies") or []
        warn = ""
        if anomalies and isinstance(anomalies[0], dict):
            an0 = anomalies[0]
            warn = _short(f"[{an0.get('kind', 'WARN')}] {an0.get('summary', '')}", 110)
        return compact, warn
    except (OSError, ValueError):
        return "", ""


def collect_running_jobs(
    log_root: str,
    run_id: str | None = None,
    *,
    now: float | None = None,
    window_s: float = 1800.0,
    limit: int = 16,
    progress_re: Pattern[str] = DEFAULT_PROGRESS_RE,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Collect active jobs from `.active_jobs.json` (supporting both `running` and `active_jobs` schemas)."""
    cur_t = time.time() if now is None else float(now)
    pool = read_active_pool(log_root, run_id=run_id)
    jobs: list[dict[str, Any]] = []

    if pool is not None:
        run_dir = os.path.join(log_root, str(run_id))
        running_map = pool.get("running") or pool.get("active_jobs") or {}
        for name, meta in running_map.items():
            logp = os.path.join(run_dir, f"{name}.log")
            age = None
            tail: list[str] = []
            if os.path.isfile(logp):
                try:
                    age = max(0, int(cur_t - os.path.getmtime(logp)))
                except OSError:
                    age = None
                tail = tail_lines(logp)
            hb = next((ln for ln in reversed(tail) if "[step-hb]" in ln), "")
            prog = next((ln for ln in reversed(tail) if progress_re.match(ln)), "")
            last_line = next(
                (ln for ln in reversed(tail) if ln and not ln.startswith("===== [par]")),
                "",
            )
            prof_line, prof_warn = read_job_prof(run_dir, name)
            m = meta or {}
            started_at = float(m.get("started_at") or m.get("started") or 0.0)
            elapsed_s = max(0, int(cur_t - started_at)) if started_at > 0 else None
            jobs.append({
                "job": name,
                "run_dir": str(run_id),
                "rung": str(m.get("rung") or (f"B{m['cur_bs']}" if m.get("cur_bs") else "")),
                "dev": m.get("dev") if m.get("dev") is not None else m.get("gpu"),
                "elapsed_s": elapsed_s,
                "log_age_s": age if age is not None else (elapsed_s or 0),
                "step_hb": _short(hb.replace("[step-hb]", "").strip()),
                "train": _short(prog),
                "last": _short(last_line, 110) if not hb and not prog else "",
                "prof": prof_line,
                "prof_warn": prof_warn,
            })
        jobs.sort(key=lambda j: (j["elapsed_s"] is None, -(j["elapsed_s"] or 0), j["job"]))
        return jobs[:limit], pool

    if not run_id:
        return [], None
    run_dir = os.path.join(log_root, str(run_id))
    if not os.path.isdir(run_dir):
        return [], None
    finished: set[str] = set()
    failed_p = os.path.join(run_dir, ".failed.json")
    if os.path.isfile(failed_p):
        try:
            with open(failed_p, encoding="utf-8") as fh:
                fd = json.load(fh)
            finished.update(fd.get("names") or [])
            finished.update(fd.get("skipped") or [])
        except (OSError, ValueError):
            pass
    for p in glob.glob(os.path.join(run_dir, "*.log")):
        name = os.path.splitext(os.path.basename(p))[0]
        if name in finished:
            continue
        try:
            age = cur_t - os.path.getmtime(p)
        except OSError:
            continue
        if age > window_s:
            continue
        tail = tail_lines(p)
        if any(
            x in ln
            for ln in tail[-4:]
            for x in (" DONE in ", "] Saved ", "Traceback (most recent call last):")
        ):
            continue
        hb = next((ln for ln in reversed(tail) if "[step-hb]" in ln), "")
        prog = next((ln for ln in reversed(tail) if progress_re.match(ln)), "")
        last_line = next(
            (ln for ln in reversed(tail) if ln and not ln.startswith("===== [par]")),
            "",
        )
        prof_line, prof_warn = read_job_prof(run_dir, name)
        jobs.append({
            "job": name,
            "run_dir": str(run_id),
            "rung": "",
            "dev": None,
            "elapsed_s": None,
            "log_age_s": int(age),
            "step_hb": _short(hb.replace("[step-hb]", "").strip()),
            "train": _short(prog),
            "last": _short(last_line, 110) if not hb and not prog else "",
            "prof": prof_line,
            "prof_warn": prof_warn,
        })
    jobs.sort(key=lambda j: j["log_age_s"])
    return jobs[:limit], None


@dataclass
class LiveStatusRenderer:
    """Configurable live-status writer outputting JSON + human-readable TXT snapshots."""

    project_name: str = "velarun"
    namespace: str = "default"
    log_subdir: str = "logs/runner"
    progress_re: Pattern[str] = DEFAULT_PROGRESS_RE
    eval_collector: Callable[[str, str], list[dict[str, Any]]] | None = None

    def _default_collect_evals(self, root: str, group: str) -> list[dict[str, Any]]:
        evals: list[dict[str, Any]] = []
        if not group:
            return evals
        rdir = os.path.join(root, "results", group)
        if not os.path.isdir(rdir):
            return evals
        for fn in sorted(os.listdir(rdir)):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(rdir, fn), encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict) and ("em" in data or "acc" in data):
                    evals.append({"file": fn, "em": data.get("em", data.get("acc"))})
            except (OSError, ValueError):
                continue
        return evals

    def write(
        self,
        *,
        store_dir: str,
        root: str,
        run_id: str,
        group: str = "",
        seen_count: int = 0,
        stats: dict[str, Any] | None = None,
        queued: int = 0,
    ) -> dict[str, Any] | None:
        if not store_dir:
            return None
        try:
            now_utc = datetime.now(timezone.utc)
            now_bj = now_utc.astimezone(timezone(timedelta(hours=8)))
            collector = self.eval_collector or self._default_collect_evals
            evals = collector(root, group)

            log_root = os.path.join(root, self.log_subdir)
            log_tail: list[str] = []
            cands: list[str] = []
            if run_id and "-" in str(run_id):
                ts_part = str(run_id).split("-", 2)[-1]
                exact = os.path.join(log_root, f"run_{ts_part}.log")
                if os.path.isfile(exact):
                    cands = [exact]
            if not cands:
                cands = sorted(glob.glob(os.path.join(log_root, "run_*.log")), key=os.path.getmtime)
            if cands:
                try:
                    with open(cands[-1], encoding="utf-8", errors="replace") as fh:
                        log_tail = [ln.rstrip("\r\n") for ln in fh.readlines()[-12:]]
                except OSError:
                    log_tail = []

            st = stats or {"done": 0, "failed": 0, "bytes": 0.0}
            up_stats = {
                "done": int(st.get("done", 0)),
                "failed": int(st.get("failed", 0)),
                "queued": int(queued),
                "mb": round(float(st.get("bytes", 0.0)), 1),
            }
            jobs, pool = collect_running_jobs(log_root, run_id=run_id, progress_re=self.progress_re)
            gpu = gpu_summary()
            payload = {
                "utc": now_utc.isoformat(timespec="seconds"),
                "utc8": now_bj.isoformat(timespec="seconds"),
                "run_id": run_id,
                "arch": self.namespace,
                "namespace": self.namespace,
                "uploader": up_stats,
                "results_seen": int(seen_count),
                "gpu": gpu,
                "pool": pool,
                "running_jobs": jobs,
                "evals": evals,
                "log_tail": log_tail,
            }
            lines_txt = [
                f"{self.project_name} Live Status | run_id={run_id} | ns={self.namespace}",
                f"Updated: {payload['utc8']} (UTC+8) / {payload['utc']} (UTC)",
                f"Uploader: done={up_stats['done']} failed={up_stats['failed']} "
                f"queued={up_stats['queued']} uploaded={up_stats['mb']}MB",
                f"GPU: {gpu or '(nvidia-smi unavailable)'}",
            ]
            if pool is not None:
                running_map = pool.get("running") or pool.get("active_jobs") or {}
                lines_txt.append(
                    f"Pool: done={len(pool.get('done') or [])}/{pool.get('total', 0)} "
                    f"running={len(running_map)} "
                    f"failed={len(pool.get('fails') or [])} "
                    f"skipped={len(pool.get('skipped') or [])} "
                    f"pending={len(pool.get('pending') or [])} "
                    f"gated={len(pool.get('gated') or [])}"
                )
            lines_txt.extend(["", f"[Running Jobs]  (active={len(jobs)})"])
            if jobs:
                for j in jobs:
                    rung_tag = f" [{j['rung']}]" if j.get("rung") else ""
                    el_tag = f" elapsed={_fmt_age(j['elapsed_s'])}" if j.get("elapsed_s") is not None else ""
                    lines_txt.append(f"  - {j['job']}{rung_tag}{el_tag}  log_age={_fmt_age(j['log_age_s'])}")
                    if j.get("step_hb"):
                        lines_txt.append(f"      hb   : {j['step_hb']}")
                    if j.get("train"):
                        lines_txt.append(f"      prog : {j['train']}")
                    if j.get("last"):
                        lines_txt.append(f"      last : {j['last']}")
                    if j.get("prof"):
                        lines_txt.append(f"      prof : {j['prof']}")
                    if j.get("prof_warn"):
                        lines_txt.append(f"      warn : {j['prof_warn']}")
            else:
                lines_txt.append("  (none)")
            lines_txt.extend(["", "[Eval Results]"])
            if evals:
                for ev in evals:
                    lines_txt.append(f"  - {ev.get('file')}: {ev.get('em')}")
            else:
                lines_txt.append("  (none)")
            if log_tail:
                lines_txt.extend(["", "[Log Tail]", *log_tail])

            live_dir = os.path.join(store_dir, "live")
            os.makedirs(live_dir, exist_ok=True)
            atomic_write_json(os.path.join(live_dir, f"{run_id}.json"), payload)
            atomic_write_text(os.path.join(live_dir, "latest_status.txt"), "\n".join(lines_txt) + "\n")
            return payload
        except Exception:
            return None
