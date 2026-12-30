"""Single Source of Truth for OS process liveness, tree termination, and worker env construction."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
from typing import Any

from velarun.logging import runlog

_NOGO_SIGNAL_ENV = "VR_NOGO_SIGNAL"
_NOGO_JOB_ENV = "VR_NOGO_JOB"
_NOGO_SCOPE_ENV = "VR_NOGO_SCOPE"
_NOGO_GROUP_ENV = "VR_NOGO_GROUP"


def pid_is_alive(pid: int) -> bool:
    """Return True if OS process `pid` currently exists."""
    p = int(pid or 0)
    if p <= 0:
        return False
    if os.name == "posix":
        try:
            os.kill(p, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
    try:
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, p)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return int(exit_code.value) == 259  # STILL_ACTIVE
            return True
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        return False


def kill_proc_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a child subprocess and its entire process group cleanly."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=5.0)
        return
    except Exception:
        pass
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=3.0)
    except Exception:
        pass


def _autoprof_hook_dir() -> str:
    return str(Path(__file__).resolve().parent.parent / "profiler" / "hook")


def hf_model_is_locally_cached(model_id: str | None, env: dict[str, str] | None = None) -> bool:
    """Return True if `model_id` is an existing local directory or has a cached HF hub snapshot on disk."""
    raw = str(model_id or "").strip()
    if not raw:
        return False
    if os.path.isdir(raw):
        return True
    e = env if env is not None else os.environ
    hub_cache = e.get("HF_HUB_CACHE") or e.get("HUGGINGFACE_HUB_CACHE")
    if not hub_cache:
        hf_home = e.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        hub_cache = os.path.join(hf_home, "hub")
    repo_dir = os.path.join(hub_cache, "models--" + raw.replace("/", "--"))
    snaps_dir = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snaps_dir):
        return False
    try:
        for entry in os.listdir(snaps_dir):
            full = os.path.join(snaps_dir, entry)
            if os.path.isdir(full) and os.path.isfile(os.path.join(full, "config.json")):
                return True
    except OSError:
        return False
    return False


def build_worker_env(
    device: int | None = None,
    *,
    base: dict[str, str] | None = None,
    cpu: bool = False,
    preserve_cuda_visible_devices: bool = False,
    eval_bs_ctrl_path: str | None = None,
    sched_pid: int | None = None,
    sched_token: str | None = None,
    sched_handshake_path: str | None = None,
    nogo_signal_path: str | None = None,
    nogo_job: str | None = None,
    nogo_scope: str | None = None,
    nogo_group: str | None = None,
    autoprof_out: str | None = None,
    autoprof_job: str | None = None,
    autoprof_root: str | None = None,
    autoprof_child_suffix: str | None = None,
    worker_tmpdir: str | None = None,
    offline_if_cached: bool = False,
    model_hint: str | None = None,
    vram_budget_gb: float | None = None,
    extra_env: dict[str, str | None] | None = None,
) -> dict[str, str]:
    """Construct isolated child process environment (GPU visibility, allocator hygiene, tmpdir, IPC, autoprof)."""
    env = dict(os.environ if base is None else base)
    if not preserve_cuda_visible_devices:
        env["CUDA_VISIBLE_DEVICES"] = "" if cpu else ("" if device is None else str(device))
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("VR_COLOR", "1" if runlog.ON else "0")
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    env.setdefault("VR_DOWNLOAD_PROGRESS", "0")
    env.setdefault("USE_HUB_KERNELS", "0")
    env.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    env.setdefault("HF_HUB_ETAG_TIMEOUT", "5")
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")

    want_offline = bool(offline_if_cached) or (
        str(env.get("VR_OFFLINE_IF_CACHED", "")).strip().lower() in ("1", "true", "yes")
    )
    if want_offline and hf_model_is_locally_cached(model_hint, env):
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")

    if os.name == "posix" and env.get("VR_DISABLE_MALLOC_HYGIENE", "0").strip() != "1":
        # Cap glibc per-thread malloc arenas and fix mmap threshold at 512 KiB so >=1 MiB
        # CPU buffers unmap back to Linux immediately on free() instead of pinning heaps.
        env.setdefault("MALLOC_ARENA_MAX", "2")
        env.setdefault("MALLOC_MMAP_THRESHOLD_", "524288")

    if worker_tmpdir:
        td_s = os.path.abspath(str(worker_tmpdir))
        os.makedirs(td_s, exist_ok=True)
        env["TMPDIR"] = td_s
        env["TEMP"] = td_s
        env["TMP"] = td_s
        env["VR_WORKER_TMPDIR"] = td_s

    if not cpu and not preserve_cuda_visible_devices:
        if os.name == "posix":
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        else:
            env.setdefault("VR_WDDM_SAFE_VRAM_FRAC", "0.86")
        if vram_budget_gb is not None and float(vram_budget_gb) > 0.0:
            env["VR_VRAM_BUDGET_GB"] = f"{float(vram_budget_gb):.2f}"
        else:
            env.pop("VR_VRAM_BUDGET_GB", None)

    if eval_bs_ctrl_path:
        ctrl_s = str(eval_bs_ctrl_path)
        env["VR_EVAL_BS_CTRL"] = ctrl_s
        env["VR_EVAL_BS_ACK"] = f"{ctrl_s}.ack"
    if sched_pid is not None and int(sched_pid) > 0:
        env["VR_SCHED_PID"] = str(int(sched_pid))
    if sched_token:
        env["VR_SCHED_TOKEN"] = str(sched_token)
    if sched_handshake_path:
        env["VR_SCHED_HANDSHAKE"] = str(sched_handshake_path)

    if nogo_signal_path:
        env[_NOGO_SIGNAL_ENV] = str(nogo_signal_path)
    if nogo_job:
        env[_NOGO_JOB_ENV] = str(nogo_job)
    if nogo_scope:
        env[_NOGO_SCOPE_ENV] = str(nogo_scope)
    if nogo_group:
        env[_NOGO_GROUP_ENV] = str(nogo_group)

    if autoprof_out:
        hook_dir = _autoprof_hook_dir()
        prev_pp = env.get("PYTHONPATH", "")
        parts = [p for p in prev_pp.split(os.pathsep) if p] if prev_pp else []
        if hook_dir not in parts:
            parts.insert(0, hook_dir)
        env["PYTHONPATH"] = os.pathsep.join(parts)
        env["VR_AUTOPROF"] = "1"
        env["VR_AUTOPROF_OUT"] = str(autoprof_out)
        env["VR_AUTOPROF_JOB"] = str(autoprof_job or "")
        env["VR_AUTOPROF_IS_GPU"] = "0" if cpu else "1"
        if autoprof_root:
            env["VR_AUTOPROF_ROOT"] = str(autoprof_root)
        env.pop("VR_AUTOPROF_OWNER_PID", None)
    elif autoprof_child_suffix and env.get("VR_AUTOPROF", "0") == "1" and env.get("VR_AUTOPROF_OUT"):
        base_out = Path(env["VR_AUTOPROF_OUT"])
        stem = base_out.name[:-len(".prof.json")] if base_out.name.endswith(".prof.json") else base_out.stem
        child_prof = base_out.parent / f"{stem}_{autoprof_child_suffix}.prof.json"
        env["VR_AUTOPROF_OUT"] = str(child_prof)
        env.pop("VR_AUTOPROF_OWNER_PID", None)

    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
    return env


__all__ = [
    "build_worker_env",
    "hf_model_is_locally_cached",
    "kill_proc_tree",
    "pid_is_alive",
]
