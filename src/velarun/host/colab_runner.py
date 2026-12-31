#!/usr/bin/env python3
"""Canonical Colab runtime lifecycle orchestrator (`velarun.host.colab_runner`).

Slim orchestrator delegating:
  - Google Drive REST API v3, parallel resume & incremental sync -> `velarun.host.drive_v3`
  - GPU floor check, orphan reaping, Triton cache, deps & AST preflight -> `velarun.host.colab_env`
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from velarun.host.colab_env import (
    ColabGpuBelowFloorError,
    _StartupTimer,
    _check_triton_conv1d_ok,
    _check_triton_mamba2_ok,
    _cprint,
    _has_resumed_result_files,
    _is_editable_inside,
    _is_pip_pkg_installed,
    _parse_smi_gpu_line,
    _probe_triton_cache_env_tag,
    _reap_pattern_safe,
    _refresh_editable_sys_path,
    _restore_triton_cache,
    _save_triton_cache,
    _start_early_model_prefetch,
    _try_fast_causal_conv1d_wheel,
    check_min_gpu_spec,
    clean_gpu_orphans,
    inject_hf_token,
    install_runtime_deps,
    preflight_check_imports,
    wrap_console_line,
)
from velarun.host.drive_v3 import DriveSyncThread, PureDriveV3, resume_from_drive


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_EXC_LINE_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt):\s")
_SURFACE_PREFIXES: tuple[str, ...] = ("[vr-par]", "[vr]", "[Boot]", "[Colab]")
_SURFACE_MARKERS: tuple[str, ...] = (
    "[ALERT]",
    "[WARN]",
    "[FAIL]",
    "[ERROR]",
    "[fail]",
    "[BYPASS]",
    "[AUDIT]",
    "[FidelityAudit]",
    "[OOM]",
    "CUDA out of memory",
    "Triton Error",
    "isolated wave failure",
    "FAILED WORKER LOG TAIL",
)


class _DriverConsoleFilter:
    """Dark Cockpit gate for the top-level driver process (`run_*.py`).

    All lines are still written verbatim to `run.log`; Colab stdout receives ONLY VelaRun
    heartbeats (`[vr-par]`), warnings/alerts/bypasses, and full failure tracebacks/tails.
    """

    def __init__(self, *, verbose: bool = False, tail_cap: int = 30) -> None:
        self.verbose = bool(verbose)
        self.recent_hidden: deque[str] = deque(maxlen=max(5, int(tail_cap)))
        self.in_traceback = False
        self.in_fail_tail = False
        self.last_emitted = False
        self.surfaced_error = False

    def should_emit(self, raw_line: str) -> bool:
        if self.verbose:
            self.last_emitted = True
            return True
        plain = _ANSI_RE.sub("", raw_line).rstrip("\r\n")
        stripped = plain.lstrip()
        if not stripped:
            self.last_emitted = False
            if self.in_fail_tail:
                return True
            if self.in_traceback:
                self.in_traceback = False
            return False

        # Preserve `wrap_console_line` 2-space indented continuation lines of an already-emitted line!
        if self.last_emitted and plain.startswith("  ") and (not self.in_traceback) and (not self.in_fail_tail):
            return True

        # Multi-line `===== FAILED WORKER LOG TAIL: ... =====` block from velarun.Scheduler
        if "===== FAILED WORKER LOG TAIL:" in plain:
            self.in_fail_tail = True
            self.surfaced_error = True
            self.last_emitted = True
            return True
        if self.in_fail_tail:
            if stripped.startswith("[vr-par]") or stripped.startswith("====="):
                self.in_fail_tail = False
            else:
                self.last_emitted = True
                return True

        # Multi-line Python Traceback block
        if stripped.startswith("Traceback (most recent call last):"):
            self.in_traceback = True
            self.surfaced_error = True
            self.last_emitted = True
            return True
        if self.in_traceback:
            if plain.startswith((" ", "\t")):
                self.last_emitted = True
                return True
            # Final exception line of the traceback (non-indented)
            self.in_traceback = False
            self.surfaced_error = True
            self.last_emitted = True
            return True

        # Always pass VelaRun heartbeats & control prefixes
        if stripped.startswith(_SURFACE_PREFIXES):
            if any(m in plain for m in ("fail=", "[ALERT]", "[FAIL]", "[ERROR]", "[fail]")):
                self.surfaced_error = True
            self.last_emitted = True
            return True

        # Always pass explicit alerts, warnings, errors, bypasses, and OOMs
        if any(m in plain for m in _SURFACE_MARKERS):
            if any(m in plain for m in ("[FAIL]", "[ERROR]", "[fail]", "isolated wave failure", "CUDA out of memory", "Triton Error")):
                self.surfaced_error = True
            self.last_emitted = True
            return True

        # Standalone exception lines (never SyntaxWarning/FutureWarning/DeprecationWarning)
        if _EXC_LINE_RE.match(plain):
            self.surfaced_error = True
            self.last_emitted = True
            return True

        self.last_emitted = False
        self.recent_hidden.append(raw_line)
        return False


def _unassign_colab_runtime(reason: str) -> None:
    print(f"[Colab] {reason}", flush=True)
    sync_fn = getattr(os, "sync", None)
    if callable(sync_fn):
        try:
            sync_fn()
        except OSError:
            pass
    try:
        from velarun.host.colab_watchdog import call_colab_runtime_unassign, unassign_runtime

        ok_un, note = call_colab_runtime_unassign()
        if not ok_un:
            print(f"[Colab] direct unassign fallback ({note})", flush=True)
            unassign_runtime(keep_pod=False)
    except Exception as exc:
        print(f"[Colab] unassign skipped: {exc}", flush=True)


def _runtime_versions_tag(work_root: Path | None = None) -> str:
    """Return compact `vr=<velarun> cel=<celeris>` version badge (bundle-aware, zero network)."""
    vr_ver = "unknown"
    try:
        from velarun import __version__ as _vr_v

        vr_ver = str(_vr_v)
    except Exception:
        pass
    cel_ver = ""
    if work_root is not None:
        cel_init = work_root / "celeris" / "src" / "celeris" / "__init__.py"
        if cel_init.is_file():
            try:
                for ln in cel_init.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]:
                    s = ln.strip()
                    if s.startswith("__version__") and "=" in s:
                        cel_ver = s.split("=", 1)[1].strip().strip("\"'")
                        break
            except Exception:
                pass
    if not cel_ver:
        try:
            import celeris as _cel  # type: ignore[import-not-found]

            cel_ver = str(getattr(_cel, "__version__", "") or "")
        except Exception:
            cel_ver = ""
    return f"vr={vr_ver} cel={cel_ver}" if cel_ver else f"vr={vr_ver}"


def _emit_dark_cockpit_boot_digest(
    *,
    proj: str,
    run_id: str,
    gpu_info_hint: Mapping[str, Any],
    resume_stats: Mapping[str, Any],
    triton_cache_meta: Mapping[str, Any] | None,
    accel_stats: Mapping[str, str],
    hf_status: str,
    suites: str = "",
    work_root: Path | None = None,
    verbose: bool = False,
) -> str:
    """Emit strict Dark Cockpit 1-line `[Boot]` digest with versions; return `[Sync]` detail for `run.log`."""
    gpu_nm = str(gpu_info_hint.get("name") or "GPU").removeprefix("NVIDIA ").strip() or "GPU"
    tot_g = float(gpu_info_hint.get("total_vram_gb") or 0.0)
    used_g = float(gpu_info_hint.get("used_vram_gb") or 0.0)
    if tot_g > 0.0:
        free_g = max(0.0, tot_g - used_g)
        gpu_desc = (
            f"{gpu_nm} ({used_g:.1f}/{tot_g:.1f}G used)"
            if used_g >= 0.2
            else f"{gpu_nm} ({free_g:.1f}G)"
        )
    else:
        gpu_desc = gpu_nm
    run_mode_s = "resumed" if resume_stats.get("reused", True) else "fresh"
    ver_tag = _runtime_versions_tag(work_root)
    proj_tag = f"{proj}({suites})" if suites else proj
    warns: list[str] = []
    if hf_status == "missing":
        warns.append("HF_TOKEN=missing")
    if accel_stats:
        ok_acc = [k for k, v in accel_stats.items() if v == "ok"]
        if not ok_acc:
            warns.append("Accel WARN (none active)")
        acc_s = f"Accel OK ({', '.join(ok_acc)})" if ok_acc else "Accel WARN (none active)"
    else:
        acc_s = "Accel checked"
    warn_s = (" | " + " | ".join(warns)) if warns else ""
    _cprint(f"[Boot] {proj_tag} | {ver_tag} | {gpu_desc} | {run_id} ({run_mode_s}){warn_s}")

    res_n = int(resume_stats.get("restored_files") or 0)
    res_b = int(resume_stats.get("restored_bytes") or 0)
    res_dt = float(resume_stats.get("dt_s") or 0.0)
    if res_n > 0:
        sz_s = (
            f"{res_b / (1024 * 1024):.1f} MiB"
            if res_b >= 1024 * 1024
            else f"{res_b / 1024.0:.1f} KiB"
        )
        res_s = f"Resume {res_n}f ({sz_s}, {res_dt:.1f}s)"
    else:
        res_s = "Resume up-to-date"

    if triton_cache_meta:
        tc_n = int(triton_cache_meta.get("initial_files") or 0)
        tc_dt = float(triton_cache_meta.get("dt_s") or 0.0)
        if triton_cache_meta.get("skipped_warm"):
            tc_s = f"TritonCache warm ({tc_n}k)"
        elif triton_cache_meta.get("restored"):
            tc_s = f"TritonCache {tc_n}k ({tc_dt:.1f}s)"
        else:
            tc_s = f"TritonCache cold ({tc_n}k)"
    else:
        tc_s = "TritonCache off"

    sync_line = f"[Sync] {res_s} | {tc_s} | {acc_s}"
    if verbose:
        _cprint(sync_line)
    return sync_line


def run_colab_launcher(
    *,
    project: str,
    bundle_name: str,
    entry_relpath: str,
    model_id: str,
    suites: str,
    run_prefix: str = "",
    force_new_run: bool = False,
    heartbeat_sec: int = 45,
    work_root: str | Path = "",
    oauth: Mapping[str, str],
    pip_pkgs: Sequence[str] = (),
    extra_setup_py: str = "",
    extra_cli_args: Sequence[str] = (),
    reap_pattern: str = "",
    skip_resume_exts: Sequence[str] = (".log", ".md", ".pt"),
    skip_resume_names: Sequence[str] = (),
    auto_unassign: bool = True,
    early_prefetch_model: bool = True,
    early_prefetch_model_fn: Callable[[Path], str | None] | None = None,
    triton_cache_sync: bool = True,
    min_gpu_vram_gb: float = 20.0,
    min_compute_cap: tuple[int, int] = (8, 0),
    cell_t0: float | None = None,
) -> int:
    """Execute the full managed Colab run lifecycle after the slim stub extracts the bundle."""
    _ = bundle_name
    t_launcher_start = time.perf_counter()
    st_timer = _StartupTimer(t0=cell_t0 if cell_t0 is not None else t_launcher_start)
    if cell_t0 is not None:
        st_timer.record("bundle_dl_extract", max(0.0, t_launcher_start - float(cell_t0)))

    proj = project.strip()
    prefix = (run_prefix or f"{proj.lower()}-").strip()
    if not prefix.endswith("-"):
        prefix += "-"
    entry_stem = Path(entry_relpath).stem
    reap_pat = reap_pattern.strip() or f"probe_.*\\.py|{entry_stem}|vr-par"
    wroot = Path(work_root) if work_root else Path(f"/content/{proj.lower()}_work")
    wroot.mkdir(parents=True, exist_ok=True)

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    if os.name == "posix" and os.environ.get("VR_DISABLE_MALLOC_HYGIENE", "0").strip() != "1":
        os.environ.setdefault("MALLOC_ARENA_MAX", "2")
        os.environ.setdefault("MALLOC_MMAP_THRESHOLD_", "524288")
    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

    verbose_st = os.environ.get("VR_VERBOSE_STARTUP", "").strip().lower() in ("1", "true", "yes")
    quiet_boot = not verbose_st

    t_p = time.perf_counter()
    sm_tag_hint, gpu_info_hint = clean_gpu_orphans(reap_pat, quiet=quiet_boot)
    st_timer.record("clean_gpu_orphans", time.perf_counter() - t_p)

    # Fail-fast before pip / Drive resume / model download if Colab silently downgraded to a sub-L4 GPU!
    if gpu_info_hint.get("name"):
        try:
            check_min_gpu_spec(
                gpu_info=gpu_info_hint,
                min_vram_gb=float(min_gpu_vram_gb),
                min_compute_cap=min_compute_cap,
                query_smi=False,
            )
        except ColabGpuBelowFloorError:
            if auto_unassign:
                _unassign_colab_runtime("Auto-unassigning downgraded sub-L4 runtime cleanly...")
            raise

    t_p = time.perf_counter()
    hf_status = inject_hf_token(quiet=quiet_boot)
    st_timer.record("inject_hf_token", time.perf_counter() - t_p)

    drive = PureDriveV3(
        client_id=oauth["client_id"],
        client_secret=oauth["client_secret"],
        refresh_token=oauth["refresh_token"],
    )

    want_triton_sync = (
        bool(triton_cache_sync)
        and os.environ.get("VR_TRITON_CACHE_SYNC", "1").strip() != "0"
    )
    triton_cache_meta: dict[str, Any] | None = None
    early_pf: tuple[threading.Thread, threading.Event] | None = None
    resume_stats: dict[str, Any] = {}
    accel_stats: dict[str, str] = {}

    try:
        def _bg_resume() -> tuple[str, str, Path, dict[str, tuple[int, int]]]:
            return resume_from_drive(
                drive,
                project=proj,
                run_prefix=prefix,
                force_new_run=bool(force_new_run),
                work_root=wroot,
                skip_resume_exts=skip_resume_exts,
                skip_resume_names=skip_resume_names,
                timer=st_timer,
                quiet=quiet_boot,
                stats_out=resume_stats,
            )

        def _bg_triton() -> dict[str, Any] | None:
            if want_triton_sync and importlib.util.find_spec("triton") is not None:
                t_tc = time.perf_counter()
                res_tc = _restore_triton_cache(
                    drive, proj, wroot, sm_tag_hint=sm_tag_hint, quiet=quiet_boot
                )
                st_timer.record("triton_cache_restore", time.perf_counter() - t_tc)
                return res_tc
            return None

        with ThreadPoolExecutor(max_workers=2) as _boot_ex:
            _resume_fut = _boot_ex.submit(_bg_resume)
            _triton_fut = _boot_ex.submit(_bg_triton)
            try:
                discovered_imports = install_runtime_deps(
                    work_root=wroot,
                    drive=drive,
                    project=proj,
                    pip_pkgs=pip_pkgs,
                    entry_relpath=entry_relpath,
                    extra_setup_py=extra_setup_py,
                    timer=st_timer,
                    quiet=quiet_boot,
                    accel_out=accel_stats,
                )
            finally:
                run_id, run_remote_fid, out_dir, uploaded_sig = _resume_fut.result()
                triton_cache_meta = _triton_fut.result()

        if want_triton_sync and triton_cache_meta is None and importlib.util.find_spec("triton") is not None:
            t_p = time.perf_counter()
            triton_cache_meta = _restore_triton_cache(
                drive, proj, wroot, sm_tag_hint=sm_tag_hint, quiet=quiet_boot
            )
            st_timer.record("triton_cache_restore", time.perf_counter() - t_p)

        sync_detail_msg = _emit_dark_cockpit_boot_digest(
            proj=proj,
            run_id=run_id,
            gpu_info_hint=gpu_info_hint,
            resume_stats=resume_stats,
            triton_cache_meta=triton_cache_meta,
            accel_stats=accel_stats,
            hf_status=hf_status,
            suites=str(suites),
            work_root=wroot,
            verbose=verbose_st,
        )

        if early_prefetch_model:
            importlib.invalidate_caches()
            prefetch_mid: str | None = None
            if early_prefetch_model_fn is not None:
                try:
                    prefetch_mid = early_prefetch_model_fn(out_dir)
                except Exception as exc:
                    _cprint(f"[Prefetch] early_prefetch_model_fn note ({exc}); skipping early prefetch")
                    prefetch_mid = None
                if not prefetch_mid and verbose_st:
                    _cprint("[Prefetch] Skipped early prefetch (early_prefetch_model_fn returned None)")
            else:
                has_resumed_ckpts = bool(uploaded_sig) or _has_resumed_result_files(out_dir)
                if has_resumed_ckpts:
                    if verbose_st:
                        _cprint(
                            f"[Prefetch] Skipped blind early prefetch of {model_id} on resumed run "
                            "(letting worker fetch only pending models)"
                        )
                else:
                    prefetch_mid = model_id
            if prefetch_mid:
                early_pf = _start_early_model_prefetch(prefetch_mid)

        t_p = time.perf_counter()
        preflight_check_imports(
            wroot / proj,
            entry_relpath=entry_relpath,
            cached_imports=discovered_imports or None,
            verbose=verbose_st,
        )
        st_timer.record("preflight_ast", time.perf_counter() - t_p)
    except BaseException:
        if early_pf is not None:
            pf_thr, pf_cancel = early_pf
            pf_cancel.set()
            pf_thr.join(timeout=5.0)
        raise

    if early_pf is not None:
        t_p = time.perf_counter()
        pf_thr, pf_cancel = early_pf
        pf_thr.join(timeout=2.0)
        if pf_thr.is_alive():
            pf_cancel.set()
            pf_thr.join(timeout=10.0)
        st_timer.record("early_prefetch_wait", time.perf_counter() - t_p)
        early_pf = None

    pre_launch_dt = max(0.0, time.perf_counter() - st_timer.t0)
    pre_launch_msg = st_timer.format_summary(label="pre_launch", top_k=6)
    try:
        slow_st_thr = float(os.environ.get("VR_SLOW_STARTUP_SEC", "") or 180.0)
    except ValueError:
        slow_st_thr = 180.0
    if verbose_st:
        _cprint(pre_launch_msg)
    elif slow_st_thr > 0.0 and pre_launch_dt >= slow_st_thr:
        _cprint(f"[WARN] slow pre_launch ({pre_launch_dt:.1f}s >= {slow_st_thr:.0f}s) — details in run.log")

    syncer = DriveSyncThread(
        drive,
        out_dir=out_dir,
        run_id=run_id,
        run_remote_fid=run_remote_fid,
        uploaded_sig=uploaded_sig,
        interval_sec=heartbeat_sec,
    )
    syncer.start()

    log_path = out_dir / "run.log"
    entry_path = wroot / entry_relpath
    if not entry_path.is_file() and (wroot / proj / entry_relpath).is_file():
        entry_path = wroot / proj / entry_relpath
    cmd = [
        sys.executable,
        "-u",
        str(entry_path),
        "--model-id",
        str(model_id),
        "--out-dir",
        str(out_dir),
        "--run-id",
        run_id,
        "--suites",
        str(suites),
        *[str(x) for x in extra_cli_args],
    ]
    launch_cmd_str = "[Launch] " + " ".join(cmd)
    if verbose_st:
        print(wrap_console_line(launch_cmd_str), flush=True)

    user_stopped = False
    rc = -1
    proc: subprocess.Popen[str] | None = None
    try:
        with open(log_path, "a", encoding="utf-8") as logf:
            logf.write(f"\n===== RUN {run_id} START {datetime.now(timezone.utc).isoformat()} =====\n")
            logf.write(sync_detail_msg + "\n")
            logf.write(launch_cmd_str + "\n")
            logf.write(pre_launch_msg + "\n")
            logf.flush()
            spawn_t0 = time.perf_counter()
            first_active_logged = False
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            assert proc.stdout is not None
            drv_filter = _DriverConsoleFilter(verbose=verbose_st)
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                if drv_filter.should_emit(line):
                    sys.stdout.write(wrap_console_line(line))
                    sys.stdout.flush()
                if not first_active_logged and (
                    "[celeris] plan(" in line
                    or "[StartupProfile] job=" in line
                ):
                    first_active_logged = True
                    now_act = time.perf_counter()
                    boot_s = now_act - spawn_t0
                    tot_s = now_act - st_timer.t0
                    act_msg = f"[StartupProfile] worker_boot={boot_s:.1f}s total_to_active={tot_s:.1f}s"
                    if verbose_st:
                        _cprint(act_msg)
                    elif slow_st_thr > 0.0 and boot_s >= slow_st_thr:
                        _cprint(f"[WARN] slow worker_boot ({boot_s:.1f}s >= {slow_st_thr:.0f}s) — details in run.log")
                    logf.write(act_msg + "\n")
                    logf.flush()
            rc = proc.wait()
            if rc != 0 and (not verbose_st) and (not drv_filter.surfaced_error) and drv_filter.recent_hidden:
                sys.stdout.write(f"\n===== FAILED DRIVER LOG TAIL (rc={rc}) =====\n")
                for h_ln in list(drv_filter.recent_hidden)[-25:]:
                    sys.stdout.write(wrap_console_line(h_ln))
                sys.stdout.flush()
            logf.write(f"===== RUN {run_id} END rc={rc} {datetime.now(timezone.utc).isoformat()} =====\n")
            logf.flush()
        if rc != 0:
            raise RuntimeError(f"{entry_relpath} exited with rc={rc}")
        return 0
    except KeyboardInterrupt:
        user_stopped = True
        print("\n[Colab] Interrupted by user — terminating entire worker process group cleanly...", flush=True)
        if early_pf is not None:
            early_pf[1].set()
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        _reap_pattern_safe(reap_pat)
        print("[Colab] Worker tree cleaned — flushing Drive uploads and KEEPING runtime alive.", flush=True)
        return 130
    finally:
        if early_pf is not None:
            pf_thr, pf_cancel = early_pf
            pf_cancel.set()
            pf_thr.join(timeout=5.0)
        syncer.stop_and_flush()
        if verbose_st:
            print(f"[Drive] Final sync complete -> gdrive:{proj}/runs/{run_id}", flush=True)
        if triton_cache_meta is not None and not user_stopped:
            _save_triton_cache(drive, proj, wroot, triton_cache_meta)
        if auto_unassign and not user_stopped:
            _unassign_colab_runtime("Auto-unassigning runtime cleanly...")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute a managed Colab session via velarun.host.colab_runner.")
    ap.add_argument("--config-json", required=True, help="Path to JSON config dict for run_colab_launcher")
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
    return int(run_colab_launcher(**cfg))


__all__ = [
    "ColabGpuBelowFloorError",
    "DriveSyncThread",
    "PureDriveV3",
    "_StartupTimer",
    "_check_triton_conv1d_ok",
    "_check_triton_mamba2_ok",
    "_cprint",
    "_has_resumed_result_files",
    "_is_editable_inside",
    "_is_pip_pkg_installed",
    "_parse_smi_gpu_line",
    "_probe_triton_cache_env_tag",
    "_reap_pattern_safe",
    "_refresh_editable_sys_path",
    "_restore_triton_cache",
    "_save_triton_cache",
    "_start_early_model_prefetch",
    "_try_fast_causal_conv1d_wheel",
    "check_min_gpu_spec",
    "clean_gpu_orphans",
    "inject_hf_token",
    "install_runtime_deps",
    "main",
    "preflight_check_imports",
    "resume_from_drive",
    "run_colab_launcher",
    "wrap_console_line",
]


if __name__ == "__main__":
    raise SystemExit(main())
