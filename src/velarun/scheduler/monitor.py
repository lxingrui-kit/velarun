"""Background telemetry monitor, live VRAM watermark tracking, and online peak profile healing."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import threading
import time
from typing import Any, Callable

from velarun.logging import runlog
from velarun.scheduler import gpu as gpu_mod

_GRAPH_MODE_PRIORITY: dict[str, int] = {
    "full": 1,
    "piecewise": 2,
    "eager": 3,
}


def _dominant_graph_mode(records: Any) -> str | None:
    """Return highest-severity Celeris graph mode among `records` (`eager` > `piecewise` > `full` > `None`)."""
    best_mode: str | None = None
    best_prio = 0
    for rec in records:
        if not isinstance(rec, dict):
            continue
        gm = str(rec.get("graph_mode") or "").strip().lower()
        prio = _GRAPH_MODE_PRIORITY.get(gm, 0)
        if prio > best_prio:
            best_prio = prio
            best_mode = gm
    return best_mode


def _fmt_compact_int(val: int) -> str:
    n = max(0, int(val))
    if n >= 1_000_000:
        return f"{n / 1_000_000.0:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000.0:.1f}k"
    return str(n)


def _format_job_progress(rec: dict[str, Any], *, now_m: float) -> str:
    """Format compact progress string `(done/total)` enriched with sub-progress or live decode activity.

    - Normal steady progress (`done > 0`, advancing, `sub_done == 0`): `(540/760)` (unchanged).
    - Multi-round / deferred-emit (`sub_done > 0`, `done < total`):
      `(0/80 · sub=142+ 485t/s)` or `(476/760 · sub=68/285 620t/s)` or `(0/80 · r=142/612 485t/s)`.
    - Wave-0 or stalled-`done` active decode (`done == 0` or `done` flat >= 30s with live tokens/steps):
      `(0/80 · 6.2ktok 485t/s)` or `(758/760 · 3.1ktok 92t/s)`.
    - Completed (`done >= total`): cleanly `(80/80)` with no trailing noise.
    """
    has_prog = rec.get("done") is not None and bool(rec.get("total"))
    done = int(rec.get("done") or 0) if has_prog else 0
    total = int(rec.get("total") or 0) if has_prog else 0
    if has_prog and total > 0 and done >= total:
        return f"({done}/{total})"

    sub_done = max(0, int(rec.get("sub_done") or 0))
    sub_total = max(0, int(rec.get("sub_total") or 0))
    sub_open = bool(rec.get("sub_open", False))
    sub_unit = str(rec.get("sub_unit") or "").strip() or "sub"
    gen_toks = max(0, int(rec.get("gen_tokens") or 0))
    dec_steps = max(0, int(rec.get("decode_steps") or 0))
    tps = float(rec.get("tps") or 0.0)

    done_changed_at = rec.get("done_changed_at")
    done_stalled = (not has_prog) or (done == 0) or (
        isinstance(done_changed_at, (int, float))
        and float(done_changed_at) > 0.0
        and (now_m - float(done_changed_at)) >= 30.0
    )

    extra = ""
    if sub_done > 0:
        if sub_total > 0 and not sub_open:
            sub_seg = f"{sub_unit}={sub_done}/{sub_total}"
        else:
            sub_seg = f"{sub_unit}={sub_done}+"
        extra = f"{sub_seg} {tps:.0f}t/s" if tps >= 1.0 else sub_seg
    elif done_stalled and (gen_toks > 0 or dec_steps > 0 or tps >= 1.0):
        if gen_toks > 0:
            tok_seg = f"{_fmt_compact_int(gen_toks)}tok"
            extra = f"{tok_seg} {tps:.0f}t/s" if tps >= 1.0 else tok_seg
        elif dec_steps > 0:
            st_seg = f"s{dec_steps}"
            extra = f"{st_seg} {tps:.0f}t/s" if tps >= 1.0 else st_seg
        elif tps >= 1.0:
            extra = f"{tps:.0f}t/s"

    if has_prog:
        return f"({done}/{total} · {extra})" if extra else f"({done}/{total})"
    return f"({extra})" if extra else ""


def _status_heartbeat_every(status_every: int | None = None) -> int:
    """Resolve periodic status-snapshot cadence (default 10 heartbeats, min 1, env `VR_STATUS_HEARTBEAT_EVERY`)."""
    if status_every is not None:
        return max(1, int(status_every))
    raw = (os.environ.get("VR_STATUS_HEARTBEAT_EVERY") or "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 10


def learn_peaks(
    profile: dict[str, float],
    *,
    profile_key: str,
    measured_peak_gb: float,
    sibling_rungs: list[tuple[int, str]] | None = None,
    current_bs: int = 0,
    blend_down_alpha: float = 0.25,
) -> float:
    """Update VRAM profile with measured peak and enforce reverse-monotonicity across batch rungs.

    - Upward observations take immediate effect (`max`).
    - Slightly lower clean observations gently decay stale conservative estimates (`blend_down_alpha`).
    - Reverse-monotonicity: any larger batch rung (`bs_other > current_bs`) already in `profile`
      is raised to at least `updated_gb` so larger batches never estimate less VRAM than smaller ones.
    """
    meas = round(max(0.0, float(measured_peak_gb)), 2)
    if meas <= 0:
        return float(profile.get(profile_key, 0.0))
    prev = float(profile.get(profile_key) or 0.0)
    if prev <= 0 or meas >= prev:
        updated = meas
    else:
        updated = round(prev * (1.0 - float(blend_down_alpha)) + meas * float(blend_down_alpha), 2)
    profile[profile_key] = updated

    if sibling_rungs and current_bs > 0:
        for bs_other, pkey_other in sibling_rungs:
            if bs_other > current_bs and pkey_other in profile:
                if float(profile[pkey_other]) < updated:
                    profile[pkey_other] = updated
    return updated


def _pct_summary(vals: list[float]) -> dict[str, float]:
    """Compute `{mean, p50, p95, max}` summary for a non-empty list of floats."""
    if not vals:
        return {}
    s = sorted(float(x) for x in vals)
    n = len(s)
    mean_v = sum(s) / float(n)
    p50_v = s[min(n - 1, int(0.50 * (n - 1)))]
    p95_v = s[min(n - 1, int(0.95 * (n - 1)))]
    return {
        "mean": round(mean_v, 2),
        "p50": round(p50_v, 2),
        "p95": round(p95_v, 2),
        "max": round(s[-1], 2),
    }


def build_job_telemetry_summary(
    rec: dict[str, Any] | None,
    *,
    job_name: str,
    total_vram_gb: float,
    elapsed_s: float,
    scheduler_stats: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build AutoProf-compatible `{job}_gpu_telemetry_summary.json` payload from a Monitor record."""
    if not isinstance(rec, dict):
        return None
    tel = rec.get("_tel")
    if not isinstance(tel, dict):
        return None
    vram_s = list(tel.get("vram_gb") or ())
    gpu_u = list(tel.get("gpu_util") or ())
    mem_u = list(tel.get("mem_util") or ())
    pwr_w = list(tel.get("power_w") or ())
    rss_s = list(tel.get("rss_gb") or ())
    n_samples = max(len(vram_s), len(gpu_u), len(rss_s))
    if n_samples <= 0 and not scheduler_stats:
        return None
    payload: dict[str, Any] = {
        "samples": int(n_samples),
        "gpu_util_pct": _pct_summary(gpu_u),
        "mem_util_pct": _pct_summary(mem_u),
        "vram_used_gb": _pct_summary(vram_s),
        "vram_total_gb": round(float(total_vram_gb), 2),
        "job_name": str(job_name),
        "elapsed_s": round(float(elapsed_s), 2),
    }
    if pwr_w:
        payload["power_w"] = _pct_summary(pwr_w)
    if rss_s:
        payload["rss_used_gb"] = _pct_summary(rss_s)
    if scheduler_stats:
        payload["scheduler"] = dict(scheduler_stats)
    return payload


def write_job_telemetry_summary(log_dir: str, job_name: str, summary: dict[str, Any] | None) -> str | None:
    """Atomically write `{log_dir}/{job_name}_gpu_telemetry_summary.json` for AutoProf consumption."""
    if not log_dir or not job_name or not summary:
        return None
    try:
        os.makedirs(log_dir, exist_ok=True)
        out_path = os.path.join(log_dir, f"{job_name}_gpu_telemetry_summary.json")
        tmp = f"{out_path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, out_path)
        return out_path
    except OSError:
        return None


class Monitor:
    """Background daemon polling GPU VRAM/util, CPU load, Host RAM, and Disk space."""

    def __init__(
        self,
        *,
        sample_s: float = 2.0,
        gpu_used_probe: Callable[[], dict[int, float]] | None = None,
        gpu_util_probe: Callable[[], dict[int, float]] | None = None,
        gpu_metrics_probe: Callable[[], dict[int, dict[str, float]]] | None = None,
        smi_apps_probe: Callable[[], dict[int, tuple[int, float]]] | None = None,
        disk_probe: Callable[[], float] | None = None,
        ram_probe: Callable[[], float | None] | None = None,
        active_snapshot_path: str | None = None,
        task_offset: int = 0,
        task_total: int = 0,
    ) -> None:
        self.sample_s = max(0.0, float(sample_s))
        self._gpu_used_probe = gpu_used_probe
        self._gpu_util_probe = gpu_util_probe
        self._gpu_metrics_probe = gpu_metrics_probe
        self._smi_apps_probe = smi_apps_probe
        self._disk_probe = disk_probe
        self._ram_probe = ram_probe
        self.active_snapshot_path = active_snapshot_path
        self._task_offset = max(0, int(task_offset))
        self._task_total = max(0, int(task_total))

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.used_gb: dict[int, float] = {}
        self.peak_used_gb: dict[int, float] = {}
        self.util_pct: dict[int, float] = {}
        self.mem_util_pct: dict[int, float] = {}
        self.power_w: dict[int, float] = {}
        self.disk_free_gb: float = 999.0
        self.avail_ram_gb: float | None = None
        self.load1: float = 0.0
        self.n_cpu: int = 1
        self._last_sample_mono: float = 0.0
        self._last_snap_sig: str = ""
        self._last_snap_write_mono: float = 0.0

        # Running jobs registered by engine: {name: {gpu, started, vram_est, live_peak, ctrl, ...}}
        self._active: dict[str, dict[str, Any]] = {}

    def register_job(self, name: str, info: dict[str, Any]) -> None:
        with self._lock:
            self._active[name] = dict(info)

    def unregister_job(self, name: str) -> dict[str, Any] | None:
        with self._lock:
            return self._active.pop(name, None)

    def update_job(self, name: str, **fields: Any) -> None:
        with self._lock:
            rec = self._active.get(name)
            if rec is not None:
                rec.update(fields)

    def active_jobs(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._active.items()}

    def snapshot(self) -> tuple[dict[int, float], dict[int, float], float | None, float]:
        """Return latest `(used_gb, util_pct, avail_ram_gb, age_s)` thread-safely."""
        with self._lock:
            age_s = (
                max(0.0, time.monotonic() - self._last_sample_mono)
                if self._last_sample_mono > 0.0
                else float("inf")
            )
            return dict(self.used_gb), dict(self.util_pct), self.avail_ram_gb, age_s

    def sample_once(self) -> None:
        metrics = self._gpu_metrics_probe() if self._gpu_metrics_probe else {}
        if metrics:
            used = {g: float(m["used_gb"]) for g, m in metrics.items() if "used_gb" in m}
            util = {g: float(m["gpu_util_pct"]) for g, m in metrics.items() if "gpu_util_pct" in m}
            mem_u = {g: float(m["mem_util_pct"]) for g, m in metrics.items() if "mem_util_pct" in m}
            pwr = {g: float(m["power_w"]) for g, m in metrics.items() if "power_w" in m}
        else:
            used = self._gpu_used_probe() if self._gpu_used_probe else {}
            util = self._gpu_util_probe() if self._gpu_util_probe else {}
            mem_u = {}
            pwr = {}
        apps = self._smi_apps_probe() if self._smi_apps_probe else {}
        disk = self._disk_probe() if self._disk_probe else 999.0
        ram = self._ram_probe() if self._ram_probe else None
        l1, ncpu = gpu_mod.cpu_load()

        # Sample per-worker Host RAM (RSS) outside the lock so `/proc` / Win32 queries never stall callers.
        with self._lock:
            rss_targets = [
                (nm, int(rec.get("pid") or 0), int(rec.get("sid") or 0))
                for nm, rec in self._active.items()
                if int(rec.get("pid") or 0) > 0 or int(rec.get("sid") or 0) > 0
            ]
        job_rss: dict[str, float] = {}
        for nm, pid_i, sid_i in rss_targets:
            rss_val = 0.0
            if os.name == "posix" and (pid_i > 0 or sid_i > 0):
                rss_val = gpu_mod.proc_tree_rss_gb(pid_i, sid=sid_i)
            if rss_val <= 0.0 and pid_i > 0:
                rss_val = gpu_mod.pid_rss_gb(pid_i)
            if rss_val > 0.0:
                job_rss[nm] = rss_val

        with self._lock:
            self.used_gb = dict(used)
            for g, u in used.items():
                self.peak_used_gb[g] = max(self.peak_used_gb.get(g, 0.0), float(u))
            self.util_pct = dict(util)
            self.mem_util_pct = dict(mem_u)
            self.power_w = dict(pwr)
            self.disk_free_gb = float(disk)
            self.avail_ram_gb = ram
            self.load1 = l1
            self.n_cpu = ncpu
            self._last_sample_mono = time.monotonic()
            # Sync live VRAM watermarks FIRST so `live_peak_gb` is current on this tick before
            # evaluating whether a GPU worker has loaded model weights for `rss_baseline_gb` latching!
            self._sync_live_vram_watermarks_locked(used, apps, util=util, mem_util=mem_u, power_w=pwr)
            for nm, rss_v in job_rss.items():
                rec = self._active.get(nm)
                if rec is None:
                    continue
                rec["live_rss_gb"] = round(float(rss_v), 3)
                rec["peak_rss_gb"] = round(max(float(rec.get("peak_rss_gb") or 0.0), float(rss_v)), 3)
                # Latch baseline RSS ONLY after a GPU worker has loaded model weights onto GPU
                # (live_peak_gb >= 1.5) or entered active graph execution (`graph_mode`), never during
                # cold `import torch/transformers/PIL` when RSS is already ~1.1 GiB before `from_pretrained`!
                started_m = float(rec.get("started") or 0.0)
                gpu_slot = rec.get("gpu")
                is_gpu_job = isinstance(gpu_slot, int) and gpu_slot >= 0
                if is_gpu_job:
                    past_boot = (
                        float(rec.get("live_peak_gb") or 0.0) >= 1.5
                        or bool(rec.get("graph_mode"))
                    )
                else:
                    past_boot = float(rss_v) >= 0.5
                if (
                    rec.get("rss_baseline_gb") is None
                    and started_m > 0.0
                    and (self._last_sample_mono - started_m) >= 15.0
                    and past_boot
                ):
                    rec["rss_baseline_gb"] = round(float(rss_v), 3)
                tel = rec.setdefault("_tel", {"vram_gb": [], "gpu_util": [], "mem_util": [], "power_w": [], "rss_gb": []})
                rss_list = tel.setdefault("rss_gb", [])
                if len(rss_list) < 20000:
                    rss_list.append(round(float(rss_v), 3))
            snap_jobs = {
                name: {
                    "gpu": rec.get("gpu"),
                    "dev": rec.get("gpu"),
                    "started": rec.get("started"),
                    "started_at": rec.get("started_wall") or rec.get("started"),
                    "vram_gb": round(float(rec.get("live_peak_gb") or rec.get("vram_est") or 0.0), 2),
                    "live_peak_gb": round(float(rec.get("live_peak_gb") or 0.0), 2),
                    "live_rss_gb": round(float(rec.get("live_rss_gb") or 0.0), 2),
                    "peak_rss_gb": round(float(rec.get("peak_rss_gb") or 0.0), 2),
                    "cur_bs": rec.get("cur_bs"),
                    "rung": f"B{rec['cur_bs']}" if rec.get("cur_bs") else "",
                    "graph_mode": rec.get("graph_mode", ""),
                    "phase": rec.get("phase", ""),
                    "done": rec.get("done"),
                    "total": rec.get("total"),
                    "sub_done": rec.get("sub_done"),
                    "sub_total": rec.get("sub_total"),
                    "gen_tokens": rec.get("gen_tokens"),
                    "tps": rec.get("tps"),
                    "chain_idx": rec.get("chain_idx"),
                    "chain_total": rec.get("chain_total"),
                    "chain_task": rec.get("chain_task"),
                    "chain_fail": rec.get("chain_fail"),
                }
                for name, rec in self._active.items()
            }

        if self.active_snapshot_path:
            self._write_active_snapshot(snap_jobs, used, util, ram, disk)

    def _sync_live_vram_watermarks_locked(
        self,
        used: dict[int, float],
        apps: dict[int, tuple[int, float]] | None = None,
        *,
        util: dict[int, float] | None = None,
        mem_util: dict[int, float] | None = None,
        power_w: dict[int, float] | None = None,
    ) -> None:
        """Promote live card/SID VRAM & hardware telemetry into active jobs."""
        by_gpu: dict[int, list[dict[str, Any]]] = {}
        for rec in self._active.values():
            g = rec.get("gpu")
            if isinstance(g, int) and g >= 0:
                by_gpu.setdefault(g, []).append(rec)

        def _append_tel(rec: dict[str, Any], g_idx: int, vram_val: float) -> None:
            tel = rec.setdefault("_tel", {"vram_gb": [], "gpu_util": [], "mem_util": [], "power_w": []})
            if vram_val > 0 and len(tel["vram_gb"]) < 20000:
                tel["vram_gb"].append(round(float(vram_val), 3))
            if util and g_idx in util and len(tel["gpu_util"]) < 20000:
                tel["gpu_util"].append(float(util[g_idx]))
            if mem_util and g_idx in mem_util and len(tel["mem_util"]) < 20000:
                tel["mem_util"].append(float(mem_util[g_idx]))
            if power_w and g_idx in power_w and len(tel["power_w"]) < 20000:
                tel["power_w"].append(float(power_w[g_idx]))

        # Build per-SID attributed VRAM when compute-apps data is available
        sid_vram: dict[tuple[int, int], float] = {}
        if apps:
            for pid, (gidx, u_gb) in apps.items():
                sid = gpu_mod.sid_of(pid)
                if sid is not None and sid > 0:
                    key = (int(gidx), int(sid))
                    sid_vram[key] = sid_vram.get(key, 0.0) + float(u_gb)

        for g, recs in by_gpu.items():
            card_u = float(used.get(g, 0.0))
            if card_u <= 0 and not sid_vram and not (util and g in util):
                continue
            if len(recs) == 1:
                r = recs[0]
                sid = int(r.get("sid") or 0)
                val = sid_vram.get((g, sid), card_u) if sid > 0 else card_u
                if val <= 0:
                    val = card_u
                if val > 0:
                    r["live_cur_gb"] = val
                    r["live_peak_gb"] = max(float(r.get("live_peak_gb") or 0.0), val)
                _append_tel(r, g, val)
                ctrl = r.get("eval_ctrl")
                if ctrl is not None and val > 0:
                    ctrl.record_vram_sample(val)
            else:
                share = card_u / float(len(recs)) if card_u > 0 else 0.0
                for r in recs:
                    sid = int(r.get("sid") or 0)
                    val = sid_vram.get((g, sid), 0.0) if sid > 0 else 0.0
                    if val <= 0:
                        val = share
                    if val > 0:
                        r["live_cur_gb"] = val
                        r["live_peak_gb"] = max(float(r.get("live_peak_gb") or 0.0), val)
                    _append_tel(r, g, val)
                    ctrl = r.get("eval_ctrl")
                    if ctrl is not None and val > 0 and sid > 0 and (g, sid) in sid_vram:
                        ctrl.record_vram_sample(val)

    def _write_active_snapshot(
        self,
        jobs: dict[str, dict[str, Any]],
        used: dict[int, float],
        util: dict[int, float],
        ram: float | None,
        disk: float,
    ) -> None:
        assert self.active_snapshot_path is not None
        body = {
            "gpu_used_gb": used,
            "gpu_util_pct": util,
            "avail_ram_gb": ram,
            "disk_free_gb": disk,
            "active_jobs": jobs,
            "running": jobs,
        }
        now_m = time.monotonic()
        try:
            sig = json.dumps(body, ensure_ascii=False, sort_keys=True)
        except Exception:
            sig = ""
        if sig and sig == self._last_snap_sig and (now_m - self._last_snap_write_mono) < 10.0:
            return
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **body,
        }
        try:
            d = os.path.dirname(os.path.abspath(self.active_snapshot_path))
            if d:
                os.makedirs(d, exist_ok=True)
            tmp = f"{self.active_snapshot_path}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, self.active_snapshot_path)
            self._last_snap_sig = sig
            self._last_snap_write_mono = now_m
        except OSError:
            pass

    def _global_task_window(
        self,
        *,
        done_n: int,
        fail_n: int,
        pending_n: int,
        active_n: int,
    ) -> tuple[int, int, int]:
        """Return `(cur_lo, cur_hi, total_tasks)` across the full DAG (and optional outer wave env)."""
        off = self._task_offset
        tot_hint = self._task_total
        if off <= 0:
            try:
                off = max(0, int(os.environ.get("VR_DAG_TASK_OFFSET", "0") or 0))
            except ValueError:
                off = 0
        if tot_hint <= 0:
            try:
                tot_hint = max(0, int(os.environ.get("VR_DAG_TASK_TOTAL", "0") or 0))
            except ValueError:
                tot_hint = 0
        local_tot = max(0, int(done_n) + int(fail_n) + int(pending_n) + int(active_n))
        dag_tot = max(1, local_tot, tot_hint, off + local_tot)
        done_before = off + int(done_n) + int(fail_n)
        act = max(1, int(active_n))
        lo = min(dag_tot, done_before + 1)
        hi = min(dag_tot, done_before + act)
        return lo, hi, dag_tot

    def format_status_line(
        self,
        *,
        done_n: int,
        fail_n: int,
        pending_n: int,
        now_utc8: datetime | None = None,
    ) -> str:
        """Format the compact periodic status snapshot line (every 10th heartbeat): UTC+8 timestamp, task slot, `[MODE]`, and `[elapsed]`."""
        now_m = time.monotonic()
        ts_dt = now_utc8 if now_utc8 is not None else datetime.now(timezone(timedelta(hours=8)))
        ts_str = ts_dt.strftime("%Y-%m-%d %H:%M:%S UTC+8")
        tag_s = runlog.paint("[vr-par]", "bold_blue")
        with self._lock:
            overall_mode = _dominant_graph_mode(self._active.values())
            ts_s = (
                runlog.paint_graph_mode(overall_mode, text=f"[{ts_str}]")
                if overall_mode
                else runlog.paint(f"[{ts_str}]", "dim")
            )
            active_n = len(self._active)
            lo_t, _hi_t, dag_tot = self._global_task_window(
                done_n=done_n,
                fail_n=fail_n,
                pending_n=pending_n,
                active_n=active_n,
            )
            fail_seg = f" {runlog.paint(f'fail={fail_n}', 'bold_red')}" if fail_n > 0 else ""
            parts: list[str] = []
            for idx_pos, (nm, rec) in enumerate(sorted(self._active.items())):
                gm = str(rec.get("graph_mode") or "").strip().lower()
                if gm in ("full", "piecewise", "eager"):
                    mode_s = runlog.paint_graph_mode(gm)
                else:
                    mode_s = runlog.paint("[INIT]", "dim")
                p_start = rec.get("phase_started") or rec.get("started")
                dt_s = ""
                if isinstance(p_start, (int, float)) and p_start > 0:
                    el = max(0.0, now_m - float(p_start))
                    if el >= 1.0:
                        dt_s = f" [{runlog.hms(el)}]"
                c_tot = int(rec.get("chain_total") or 0)
                c_idx = int(rec.get("chain_idx") or 0)
                c_task = str(rec.get("chain_task") or "").strip()
                c_fail = int(rec.get("chain_fail") or 0)
                if c_tot > 1 and c_task and active_n == 1 and done_n == 0 and fail_n == 0 and pending_n == 0:
                    cf_seg = f" {runlog.paint(f'fail={c_fail}', 'bold_red')}" if c_fail > 0 else ""
                    lbl = f"task={c_idx}/{c_tot}{cf_seg}"
                elif active_n == 1:
                    lbl = f"task={lo_t}/{dag_tot}{fail_seg}"
                else:
                    cur_i = min(dag_tot, lo_t + idx_pos)
                    lbl = f"task={cur_i}/{dag_tot} {nm}"
                parts.append(f"{lbl} {mode_s}{dt_s}")
        if not parts:
            fail_seg = f" {runlog.paint(f'fail={fail_n}', 'bold_red')}" if fail_n > 0 else ""
            return runlog.wrap_line(f"{tag_s} {ts_s} idle done={done_n}{fail_seg} pend={pending_n}")
        return runlog.wrap_line(f"{tag_s} {ts_s} {' | '.join(parts[:6])}")

    def format_fill_line(
        self,
        *,
        done_n: int,
        fail_n: int,
        pending_n: int,
        total_vram_by_card: dict[int, float],
        hb_tick: int = 1,
        now_utc8: datetime | None = None,
        status_every: int | None = None,
    ) -> str:
        """Format live heartbeat line; swaps to `format_status_line` every `status_every` beats (default 10)."""
        cadence = _status_heartbeat_every(status_every)
        if hb_tick > 0 and (hb_tick % cadence == 0):
            return self.format_status_line(
                done_n=done_n,
                fail_n=fail_n,
                pending_n=pending_n,
                now_utc8=now_utc8,
            )
        with self._lock:
            sorted_cards = sorted(total_vram_by_card)
            single_card = len(sorted_cards) == 1
            gpu_bits: list[str] = []
            card_modes: list[str | None] = []
            for g in sorted_cards:
                u = self.used_gb.get(g, 0.0)
                t = total_vram_by_card[g]
                ut = self.util_pct.get(g)
                ut_s = f" {ut:.0f}%" if ut is not None else ""
                gpu_bits.append(f"G{g}:{u:.1f}/{t:.0f}G{ut_s}")
                card_recs = [
                    rec
                    for rec in self._active.values()
                    if rec.get("gpu") == g or rec.get("gpu") is None
                ]
                if not card_recs and single_card:
                    card_recs = [
                        rec
                        for rec in self._active.values()
                        if not (isinstance(rec.get("gpu"), int) and rec.get("gpu") < 0)
                    ]
                card_modes.append(_dominant_graph_mode(card_recs))
            now_m_fill = time.monotonic()
            only_rec = next(iter(self._active.values())) if len(self._active) == 1 else None
            is_single_chain = (
                done_n == 0
                and fail_n == 0
                and pending_n == 0
                and only_rec is not None
                and int(only_rec.get("chain_total") or 0) > 1
                and bool(str(only_rec.get("chain_task") or "").strip())
            )
            is_single_direct = (
                done_n == 0
                and fail_n == 0
                and pending_n == 0
                and only_rec is not None
                and not is_single_chain
            )
            active_bits = []
            for nm, rec in sorted(self._active.items()):
                cur_b_v = int(rec.get("cur_bs") or 0)
                live_b_v = int(rec.get("live_bs") or 0)
                rem_v = int(rec.get("remaining_items") or 0)
                if cur_b_v > 0:
                    if live_b_v > 0 and live_b_v < cur_b_v and rem_v > live_b_v:
                        bs_s = f"@b{live_b_v}/{cur_b_v}"
                    else:
                        bs_s = f"@b{cur_b_v}"
                else:
                    bs_s = ""
                gm = str(rec.get("graph_mode") or "").strip().lower()
                prog = _format_job_progress(rec, now_m=now_m_fill)
                c_tot = int(rec.get("chain_total") or 0)
                c_idx = int(rec.get("chain_idx") or 0)
                c_task = str(rec.get("chain_task") or "").strip()
                if is_single_chain:
                    disp_nm = c_task
                elif is_single_direct:
                    disp_nm = c_task or nm
                elif c_tot > 1 and c_task:
                    disp_nm = f"{c_task}[{c_idx}/{c_tot}]"
                else:
                    disp_nm = nm
                entry = f"{disp_nm}{bs_s}{prog}"
                if gm in ("full", "piecewise", "eager"):
                    active_bits.append(runlog.paint_graph_mode(gm, text=entry))
                else:
                    active_bits.append(runlog.paint(entry, "green"))
            tag_s = runlog.paint("[vr-par]", "bold_blue")
            if not gpu_bits:
                gpu_s = "[]"
            elif len(set(card_modes)) == 1:
                m0 = card_modes[0]
                gpu_txt = f"[{' '.join(gpu_bits)}]"
                gpu_s = runlog.paint_graph_mode(m0, text=gpu_txt) if m0 else runlog.paint(gpu_txt, "cyan")
            else:
                painted_segs = [
                    runlog.paint_graph_mode(cm, text=bit) if cm else runlog.paint(bit, "cyan")
                    for bit, cm in zip(gpu_bits, card_modes)
                ]
                gpu_s = f"[{' '.join(painted_segs)}]"
            if is_single_chain and only_rec is not None:
                c_idx = int(only_rec.get("chain_idx") or 0)
                c_tot = int(only_rec.get("chain_total") or 0)
                c_fail = int(only_rec.get("chain_fail") or 0)
                cf_seg = f" {runlog.paint(f'fail={c_fail}', 'bold_red')}" if c_fail > 0 else ""
                active_tail = f" {active_bits[0]}" if active_bits else ""
                return runlog.wrap_line(f"{tag_s} task={c_idx}/{c_tot}{cf_seg} {gpu_s}{active_tail}")
            lo_t, hi_t, dag_tot = self._global_task_window(
                done_n=done_n,
                fail_n=fail_n,
                pending_n=pending_n,
                active_n=len(self._active),
            )
            fail_seg = f" {runlog.paint(f'fail={fail_n}', 'bold_red')}" if fail_n > 0 else ""
            if len(self._active) == 1:
                active_tail = f" {active_bits[0]}" if active_bits else ""
                return runlog.wrap_line(f"{tag_s} task={lo_t}/{dag_tot}{fail_seg} {gpu_s}{active_tail}")
            if len(self._active) > 1:
                active_tail = f" {','.join(active_bits[:6])}" if active_bits else ""
                return runlog.wrap_line(f"{tag_s} task={lo_t}-{hi_t}/{dag_tot}{fail_seg} {gpu_s}{active_tail}")
            return runlog.wrap_line(
                f"{tag_s} done={done_n}{fail_seg} pend={pending_n} "
                f"run=0 {gpu_s}"
            )

    def _loop(self) -> None:
        while not self._stop.wait(self.sample_s):
            try:
                self.sample_once()
            except Exception:
                pass

    def start(self) -> None:
        if self.sample_s <= 0 or self._thread is not None:
            return
        self.sample_once()
        self._thread = threading.Thread(target=self._loop, name="vr-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            try:
                t.join(timeout=2.0)
            except Exception:
                pass
        self._thread = None
