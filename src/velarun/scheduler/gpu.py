"""Hardware probing (GPU/CPU/Host-RAM with cgroup v1 & v2), EvalBatchController, and process runner."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable

from velarun.logging import runlog
from velarun.scheduler import _nvml
from velarun.scheduler.budget import (
    DEADLINE_EXIT_CODE,
    EtaOverrunGuard,
    effective_job_timeout_s,
    parse_step_hb,
    should_stop_for_deadline,
)
from velarun.worker import ipc_schema

OOM_PAT = re.compile(
    r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: out of memory",
    re.IGNORECASE,
)
_MODEL_LOAD_OOM_PAT = re.compile(
    r"caching_allocator_warmup|from_pretrained|_load_pretrained_model|load_frozen_base_model",
    re.IGNORECASE,
)
_RESIDENT_ISOLATED_FAIL_PAT = re.compile(
    r"ResidentWorker had isolated failure|\[ResidentChain\]\[ERROR\] Isolated failure",
    re.IGNORECASE,
)
from velarun.worker.nogo import (
    NOGO_EXIT_CODE,
    NOGO_GROUP_ENV,
    NOGO_JOB_ENV,
    NOGO_SCOPE_ENV,
    NOGO_SIGNAL_ENV,
)

FLASH_EVICT_EXIT_CODE = 86
TAINTED_RECYCLE_EXIT_CODE = 88
RAM_PRESSURE_RECYCLE_EXIT_CODE = 89

_OOM_INUSE_RE = re.compile(r"Process(?:\s+\d+)?\s+has\s+([0-9.]+)\s*(GiB|MiB)\s+memory in use", re.IGNORECASE)
_OOM_ALLOC_RE = re.compile(r"([0-9.]+)\s*(GiB|MiB)\s+already allocated", re.IGNORECASE)
_OOM_TRIED_RE = re.compile(r"Tried to allocate\s+([0-9.]+)\s*(GiB|MiB)", re.IGNORECASE)
_ANSI_ESC_RE = re.compile(r"\x1b\[[0-9;]*m")
_STARTUP_SEC_RE = re.compile(r"\b(?:boot|total|init)=([0-9.]+)s\b")
_CELERIS_PLAN_MODE_RE = re.compile(
    r"\[celeris\]\s+(?:plan\([^)]*\):\s+.*?\bgraph=|active_mode=)(full|piecewise|eager)\b",
    re.IGNORECASE,
)
_CELERIS_DOWNGRADE_MODE_RE = re.compile(
    r"\[celeris\]\s+auto-downgrade\s+\S+\s*->\s*(full|piecewise|eager)\b",
    re.IGNORECASE,
)
_CHAIN_TASK_RE = re.compile(
    r"\[(?:ResidentWorker|IsolatedRunner)\]\s+\((\d+)/(\d+)\)\s+Task=([A-Za-z0-9_.-]+)"
)
_CHAIN_FAIL_RE = re.compile(
    r"\[(?:ResidentWorker|IsolatedRunner)\]\[ERROR\]\s+Isolated failure in task=([A-Za-z0-9_.-]+)"
)


def _to_gb(val: str, unit: str) -> float:
    x = float(val)
    return x / 1024.0 if unit.lower() == "mib" else x


def parse_oom_gb(log_text: str) -> float | None:
    """Extract estimated VRAM need (GiB) from a PyTorch CUDA OOM traceback."""
    inuse = [
        _to_gb(m.group(1), m.group(2))
        for m in _OOM_INUSE_RE.finditer(log_text)
    ]
    if not inuse:
        inuse = [
            _to_gb(m.group(1), m.group(2))
            for m in _OOM_ALLOC_RE.finditer(log_text)
        ]
    tried = [
        _to_gb(m.group(1), m.group(2))
        for m in _OOM_TRIED_RE.finditer(log_text)
    ]
    if not inuse and not tried:
        return None
    base = max(inuse) if inuse else 0.0
    extra = max(tried) if tried else 0.0
    return round(base + extra, 2)


def is_oom_log(log_text: str) -> bool:
    return bool(OOM_PAT.search(log_text or ""))


def is_resident_isolated_failure_log(log_text: str) -> bool:
    """Return True if `log_text` reports an isolated failure inside a resident chain worker."""
    return bool(_RESIDENT_ISOLATED_FAIL_PAT.search(log_text or ""))


_DETERMINISTIC_NONRETRYABLE_PAT = re.compile(
    r"(?m)^(?:[\w.]+?\.)?"
    r"(VelarunBypassError|CelerisBypassError|GPUExclusiveLockTimeoutError|ModuleNotFoundError|ImportError|"
    r"SyntaxError|IndentationError|NameError|TypeError|AttributeError|UnboundLocalError)\s*:"
)


def is_deterministic_nonretryable_log(log_text: str) -> str | None:
    """Return deterministic exception class name when retrying a failed job cannot possibly succeed.

    Inspects the final Python traceback block (if any) so transient network/IO errors remain
    retryable while deterministic config/bypass/code bugs fail fast without burning GPU minutes.
    """
    text = log_text or ""
    if not text or is_oom_log(text):
        return None
    tb_parts = re.split(r"(?=Traceback \(most recent call last\):)", text)
    target = tb_parts[-1] if tb_parts else text
    matches = list(_DETERMINISTIC_NONRETRYABLE_PAT.finditer(target))
    if not matches:
        return None
    return matches[-1].group(1)


def is_model_load_oom_log(log_text: str) -> bool:
    """Return True when every fatal CUDA OOM in `log_text` occurred during model load, not batch execution.

    Distinguishes weight-loading OOMs (`from_pretrained` / `caching_allocator_warmup`) from
    decode/prefill batch-size OOMs so `Scheduler` does not blindly downshift batch rungs
    (`b64 -> b48 -> b32`) and re-run an entire resident chain when shrinking batch size cannot help.
    """
    text = log_text or ""
    if not is_oom_log(text) or not _MODEL_LOAD_OOM_PAT.search(text):
        return False
    tb_parts = re.split(r"(?=Traceback \(most recent call last\):)", text)
    tb_blocks = [p for p in tb_parts if p.startswith("Traceback (most recent call last):")]
    if tb_blocks:
        oom_blocks = [b for b in tb_blocks if is_oom_log(b)]
        if not oom_blocks:
            return False
        return all(bool(_MODEL_LOAD_OOM_PAT.search(b)) for b in oom_blocks)
    return True


_UUID_TO_IDX_CACHE: dict[str, int] | None = None
_UUID_CACHE_LOCK = threading.Lock()


def gpus() -> list[tuple[int, str, float]]:
    """Return `[(gpu_idx, gpu_name, total_vram_gb), ...]` respecting `CUDA_VISIBLE_DEVICES`."""
    nv = _nvml.nvml_gpus()
    if nv is not None:
        return nv
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.strip()
    except Exception:
        return []
    rows: list[tuple[int, str, float]] = []
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            try:
                rows.append((int(parts[0]), parts[1], round(float(parts[2]) / 1024.0, 2)))
            except ValueError:
                continue
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        try:
            vis = [int(x) for x in cvd.split(",") if x.strip() != ""]
            filtered = [r for r in rows if r[0] in vis]
            if filtered:
                return filtered
        except ValueError:
            pass
    return rows


def gpu_used() -> dict[int, float]:
    """Return `{gpu_idx: used_vram_gb}` via zero-fork ctypes NVML (falling back to `nvidia-smi`)."""
    nv = _nvml.nvml_gpu_used()
    if nv is not None:
        return nv
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
    except Exception:
        return {}
    res: dict[int, float] = {}
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 2:
            try:
                res[int(parts[0])] = round(float(parts[1]) / 1024.0, 3)
            except ValueError:
                continue
    return res


def gpu_total() -> dict[int, float]:
    return {idx: tot for idx, _name, tot in gpus()}


def gpu_util() -> dict[int, float]:
    """Return `{gpu_idx: sm_util_pct}` via zero-fork ctypes NVML (falling back to `nvidia-smi`)."""
    nv = _nvml.nvml_gpu_util()
    if nv is not None:
        return nv
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
    except Exception:
        return {}
    res: dict[int, float] = {}
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 2:
            try:
                res[int(parts[0])] = float(parts[1])
            except ValueError:
                continue
    return res


def gpu_metrics() -> dict[int, dict[str, float]]:
    """Return `{gpu_idx: {used_gb, total_gb, gpu_util_pct, mem_util_pct, power_w}}` via NVML or `nvidia-smi`."""
    nv = _nvml.nvml_gpu_metrics()
    if nv is not None:
        return nv
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
    except Exception:
        return {}
    res: dict[int, dict[str, float]] = {}
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            used_gb = round(float(parts[1]) / 1024.0, 3)
            total_gb = round(float(parts[2]) / 1024.0, 3)
            gpu_u = float(parts[3])
            mem_u = float(parts[4])
            rec: dict[str, float] = {
                "used_gb": used_gb,
                "total_gb": total_gb,
                "gpu_util_pct": gpu_u,
                "mem_util_pct": mem_u,
            }
            if len(parts) >= 6:
                try:
                    rec["power_w"] = float(parts[5])
                except ValueError:
                    pass
            res[idx] = rec
        except ValueError:
            continue
    return res


def _gpu_uuid_to_index() -> dict[str, int]:
    global _UUID_TO_IDX_CACHE
    with _UUID_CACHE_LOCK:
        if _UUID_TO_IDX_CACHE is not None:
            return dict(_UUID_TO_IDX_CACHE)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
    except Exception:
        return {}
    res: dict[str, int] = {}
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 2:
            try:
                res[parts[1]] = int(parts[0])
            except ValueError:
                continue
    if res:
        with _UUID_CACHE_LOCK:
            _UUID_TO_IDX_CACHE = dict(res)
    return res


def smi_apps() -> dict[int, tuple[int, float]]:
    """Return `{pid: (gpu_idx, used_vram_gb)}` via NVML (falling back to `nvidia-smi --query-compute-apps`)."""
    nv = _nvml.nvml_smi_apps()
    if nv is not None:
        return nv
    uuid_map = _gpu_uuid_to_index()
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout.strip()
    except Exception:
        return {}
    res: dict[int, tuple[int, float]] = {}
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 3:
            continue
        try:
            gidx = uuid_map.get(parts[0], 0)
            pid = int(parts[1])
            used_gb = round(float(parts[2]) / 1024.0, 3)
            res[pid] = (gidx, used_gb)
        except ValueError:
            continue
    return res


def sid_of(pid: int) -> int | None:
    """Return POSIX session ID of `pid` from `/proc/<pid>/stat` (or `os.getsid`)."""
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="utf-8", errors="ignore") as fh:
            tail = fh.read().rsplit(")", 1)[-1].split()
        if len(tail) >= 4:
            return int(tail[3])
    except (OSError, ValueError, IndexError):
        pass
    if hasattr(os, "getsid"):
        try:
            return int(os.getsid(int(pid)))
        except OSError:
            pass
    return None


def cpu_quota() -> float:
    """Return effective CPU core quota respecting cgroup v2 (`cpu.max`) and v1 (`cfs_quota_us`)."""
    _, n_cpu = cpu_load()
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as fh:
            parts = fh.read().strip().split()
        if len(parts) >= 2 and parts[0] != "max":
            q, p = float(parts[0]), float(parts[1])
            if q > 0 and p > 0:
                return round(min(float(n_cpu), q / p), 2)
    except (OSError, ValueError):
        pass
    try:
        q = _read_int_file("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        p = _read_int_file("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q is not None and p is not None and q > 0 and p > 0:
            return round(min(float(n_cpu), float(q) / float(p)), 2)
    except Exception:
        pass
    return float(n_cpu)


def pid_rss_gb(pid: int) -> float:
    """Return resident Host RAM (GiB) of process `pid` cross-platform (0.0 if unavailable)."""
    if int(pid or 0) <= 0:
        return 0.0
    from velarun.worker.torch_guard import process_rss_gb

    return process_rss_gb(int(pid))


def proc_tree_rss_gb(root_pid: int, *, sid: int = 0) -> float:
    """Sum `VmRSS` (GiB) across `root_pid`, all of its `/proc` descendants (even across `setsid()`), and `sid`."""
    if not os.path.isdir("/proc") or (int(root_pid or 0) <= 0 and int(sid or 0) <= 0):
        return 0.0
    rpid = int(root_pid or 0)
    rsid = int(sid or 0)
    children_by_ppid: dict[int, list[int]] = {}
    rss_kb_by_pid: dict[int, int] = {}
    sid_pids: set[int] = set()
    try:
        for ent in os.listdir("/proc"):
            if not ent.isdigit():
                continue
            pid = int(ent)
            ppid = 0
            rss_kb = 0
            try:
                with open(f"/proc/{pid}/status", encoding="utf-8", errors="ignore") as fh:
                    for ln in fh:
                        if ln.startswith("PPid:"):
                            ppid = int(ln.split()[1])
                        elif ln.startswith("VmRSS:"):
                            rss_kb = int(ln.split()[1])
                            break
            except (OSError, ValueError, IndexError):
                continue
            rss_kb_by_pid[pid] = rss_kb
            if ppid > 0:
                children_by_ppid.setdefault(ppid, []).append(pid)
            if rsid > 0 and sid_of(pid) == rsid:
                sid_pids.add(pid)
    except OSError:
        return 0.0
    visited: set[int] = set(sid_pids)
    stack: list[int] = list(sid_pids)
    if rpid > 0 and rpid not in visited:
        visited.add(rpid)
        stack.append(rpid)
    while stack:
        cur = stack.pop()
        for ch in children_by_ppid.get(cur, ()):
            if ch not in visited:
                visited.add(ch)
                stack.append(ch)
    total_kb = sum(rss_kb_by_pid.get(p, 0) for p in visited)
    return round(total_kb / (1024.0 * 1024.0), 3)


def sid_rss_gb(sid: int) -> float:
    """Sum `VmRSS` (GiB) across all `/proc/<pid>` processes belonging to session `sid`."""
    if not os.path.isdir("/proc") or sid <= 0:
        return 0.0
    return proc_tree_rss_gb(0, sid=int(sid))


def disk_avail_gb(path: str | None = None) -> float:
    try:
        return round(shutil.disk_usage(path or os.getcwd()).free / (1024.0 ** 3), 2)
    except OSError:
        return 999.0


def cpu_load() -> tuple[float, int]:
    """Return `(1min_load_avg, cpu_count)` (returns `(0.0, n_cpu)` on Windows)."""
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        n_cpu = os.cpu_count() or 1
    try:
        l1 = float(os.getloadavg()[0])
    except (AttributeError, OSError):
        l1 = 0.0
    return round(l1, 2), max(1, int(n_cpu))


def _read_int_file(path: str) -> int | None:
    try:
        with open(path, encoding="utf-8") as fh:
            raw = fh.read().strip()
        if not raw or raw == "max":
            return None
        return int(raw)
    except (OSError, ValueError):
        return None


def _read_kv_file(path: str) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for ln in fh:
                parts = ln.split()
                if len(parts) >= 2:
                    try:
                        out[parts[0]] = int(parts[1])
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def host_avail_ram_gb(
    *,
    meminfo_path: str = "/proc/meminfo",
    cgroup_root: str | None = None,
    proc_cgroup: str = "/proc/self/cgroup",
    cgroup_v2_dir: str = "/sys/fs/cgroup",
    cgroup_v1_dir: str = "/sys/fs/cgroup/memory",
) -> float | None:
    """Return effective available Host RAM (GiB), respecting both cgroup v2 & cgroup v1 limits.

    Accounts for reclaimable page cache (`inactive_file`) inside cgroups so cached model
    shards do not falsely appear as unavailable RAM.
    """
    if cgroup_root is not None:
        cgroup_v2_dir = cgroup_root
        cgroup_v1_dir = os.path.join(cgroup_root, "memory")

    host_avail_bytes: int | None = None
    try:
        with open(meminfo_path, encoding="utf-8") as fh:
            mem_free = mem_cached = mem_buffers = mem_avail = None
            for ln in fh:
                if ln.startswith("MemAvailable:"):
                    mem_avail = int(ln.split()[1]) * 1024
                elif ln.startswith("MemFree:"):
                    mem_free = int(ln.split()[1]) * 1024
                elif ln.startswith("Cached:"):
                    mem_cached = int(ln.split()[1]) * 1024
                elif ln.startswith("Buffers:"):
                    mem_buffers = int(ln.split()[1]) * 1024
            if mem_avail is not None:
                host_avail_bytes = mem_avail
            elif mem_free is not None:
                host_avail_bytes = mem_free + (mem_cached or 0) + (mem_buffers or 0)
    except (OSError, ValueError):
        pass

    cg_avail_bytes: int | None = None
    v2_dirs = [cgroup_v2_dir]
    v1_dirs = [cgroup_v1_dir]
    if proc_cgroup:
        try:
            with open(proc_cgroup, encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    parts = ln.strip().split(":", 2)
                    if len(parts) != 3:
                        continue
                    if parts[0] == "0" and parts[2].startswith("/"):
                        rel = parts[2].strip("/")
                        while rel:
                            v2_dirs.append(os.path.join(cgroup_v2_dir, rel))
                            rel = os.path.dirname(rel)
                    elif "memory" in parts[1].split(",") and parts[2].startswith("/"):
                        sub = parts[2].strip("/")
                        if sub:
                            v1_dirs.insert(0, os.path.join(cgroup_v1_dir, sub))
        except OSError:
            pass
    v2_cands: list[int] = []
    for d2 in v2_dirs:
        v2_max = _read_int_file(os.path.join(d2, "memory.max"))
        v2_cur = _read_int_file(os.path.join(d2, "memory.current"))
        if v2_max is not None and v2_cur is not None and v2_max > 0 and v2_max < (1 << 55):
            stat = _read_kv_file(os.path.join(d2, "memory.stat"))
            reclaim = int(stat.get("inactive_file", 0)) + int(stat.get("slab_reclaimable", 0))
            effective_used = max(0, v2_cur - reclaim)
            v2_cands.append(max(0, v2_max - effective_used))
    if v2_cands:
        cg_avail_bytes = min(v2_cands)
    else:
        for d1 in v1_dirs:
            v1_max = _read_int_file(os.path.join(d1, "memory.limit_in_bytes"))
            v1_cur = _read_int_file(os.path.join(d1, "memory.usage_in_bytes"))
            if v1_max is not None and v1_cur is not None and v1_max > 0 and v1_max < (1 << 55):
                stat = _read_kv_file(os.path.join(d1, "memory.stat"))
                reclaim = int(stat.get("total_inactive_file", stat.get("inactive_file", 0)))
                effective_used = max(0, v1_cur - reclaim)
                cg_avail_bytes = max(0, v1_max - effective_used)
                break

    cands = [b for b in (host_avail_bytes, cg_avail_bytes) if b is not None]
    if not cands:
        return None
    return round(min(cands) / (1024.0 ** 3), 2)


def dynamic_vram_reserve_gb(
    total_or_free_gb: float,
    *,
    frac: float = 0.03,
    floor_gb: float = 0.0,
    explicit_gb: float | None = None,
    platform_floor: bool = False,
) -> float:
    """Compute GPU VRAM reserve dynamically from live remaining/total GiB with OS-aware safety floor."""
    if explicit_gb is not None:
        return round(max(0.0, float(explicit_gb)), 2)
    tot = max(0.0, float(total_or_free_gb))
    eff_floor = float(floor_gb)
    if platform_floor and tot > 0.0:
        if os.name == "nt":
            # Windows WDDM reserves dedicated VRAM for desktop compositor & prevents silent PCIe RAM spill
            eff_floor = max(eff_floor, min(1.4, tot * 0.14))
        else:
            # Continuous Linux CUDA safety floor (~6% of VRAM, smoothly bounded [0.5, 10%])
            eff_floor = max(eff_floor, min(tot * 0.10, max(0.5, tot * 0.06)))
    val = tot * max(0.0, float(frac))
    return round(max(eff_floor, val), 2)


def dynamic_ram_reserve_gb(
    avail_ram_gb: float | None = None,
    *,
    frac: float = 0.10,
    floor_gb: float = 0.0,
    explicit_gb: float | None = None,
) -> float:
    """Compute Host RAM reserve dynamically from live available GiB."""
    if explicit_gb is not None:
        return round(max(0.0, float(explicit_gb)), 2)
    if avail_ram_gb is None:
        return round(max(0.0, float(floor_gb)), 2)
    val = max(0.0, float(avail_ram_gb)) * max(0.0, float(frac))
    return round(max(float(floor_gb), val), 2)


class EvalBatchController:
    """Single-controller dynamic eval batch-size coordinator (file-backed IPC with worker).

    Protocol:
      - Controller writes `{"target_bs": N, "seq": K, "reason": "..."}` atomically to `ctrl_path`.
      - Worker polls `ctrl_path` between batches, adopts `target_bs`, and writes
        `{"ack_seq": K, "active_bs": N, "step": S, "spd_s": ...}` to `ctrl_path + ".ack"`,
        OR reports an in-process CUDA OOM rollback via `{"oom_bs": N, "fallback_bs": M, ...}`.
      - Supports proven-safe 1.5x intermediate rollback on OOM and phase-change unlock (`clear_oom_cap`).
    """

    def __init__(
        self,
        job_name: str,
        initial_bs: int,
        *,
        ctrl_dir: str | None = None,
        max_bs: int = 0,
        min_bs: int = 1,
    ) -> None:
        self._lock = threading.RLock()
        self.job_name = str(job_name)
        self.initial_bs = max(int(min_bs), int(initial_bs))
        self.cur_bs = self.initial_bs
        self.proven_safe_bs = self.initial_bs
        env_max = os.environ.get("VR_MAX_EVAL_BS", "").strip()
        if int(max_bs or 0) > 0:
            self.max_bs = max(self.initial_bs, int(max_bs))
        elif env_max:
            try:
                self.max_bs = max(self.initial_bs, int(env_max))
            except ValueError:
                self.max_bs = 0
        else:
            self.max_bs = 0  # 0 = uncapped (bounded dynamically by live VRAM & OOM ceiling)
        self._sched_max_bs: int = self.max_bs
        self.min_bs = max(1, int(min_bs))
        self.oom_cap_bs: int | None = None
        self.oom_was_contention: bool = False
        self.oom_phase: str = ""
        self.oom_lanes: int = 1
        self.oom_free_gb: float = 0.0
        self.oom_count: int = 0
        self.solo_ooms: int = 0
        self.phase_solo_ooms: int = 0
        self.pending_target: int | None = None
        self.pending_seq: int = 0
        self._pending_is_downshift: bool = False
        self.last_ctrl_alert: str = ""
        self.seq: int = 0
        self.step_count: int = 0
        self.gpu_steps: int = 0
        self.client_id: str = ""
        self.client_gen: int = 0
        self._last_ack_step: int = 0
        self._stale_ack_sig: tuple[int, int] | None = None
        self._hb_base_done: dict[str, int] = {}
        self.last_phase: str = ""
        self.last_spd_s: float | None = None
        self.last_tokens_per_sec: float = 0.0
        self.gen_tokens: int = 0
        self.decode_steps: int = 0
        self.sub_done: int = 0
        self.sub_total: int = 0
        self.sub_open: bool = False
        self.sub_unit: str = ""
        self.last_change_ts: float = time.time()
        self.last_live_bs: int = 0
        self.peak_live_bs: int = 0
        self.live_bs_reported: bool = False
        self.last_total_items: int = 0
        self.last_active_tokens: int = 0
        self.peak_active_tokens: int = 0
        self.token_budget_pauses: int = 0
        self.watermark_pauses: int = 0
        self.torch_reserved_gb: float = 0.0
        self.torch_allocated_gb: float = 0.0
        self.dxgi_nonlocal_gb: float = 0.0
        self.fixed_pool: bool = False
        self.bs_vram_samples: list[tuple[int, float]] = []
        self.bs_peak_vram: dict[int, float] = {}
        self.bs_spd_samples: dict[int, float] = {}
        self.bs_tps_samples: dict[int, float] = {}
        self.min_vram_gb: float = 0.0

        self.sched_pid: int = os.getpid()
        self.sched_token: str = secrets.token_hex(16)

        base_dir = ctrl_dir or tempfile.gettempdir()
        os.makedirs(base_dir, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", self.job_name)[:64]
        self._nonce: str = secrets.token_hex(4)
        self.ctrl_path = os.path.join(base_dir, f"vr_eval_bs_{safe}_{os.getpid()}_{self._nonce}.json")
        self.ack_path = self.ctrl_path + ".ack"
        self._write_ctrl(self.cur_bs, reason="init")

    def _write_ctrl(
        self,
        target_bs: int,
        *,
        reason: str = "",
        allow_reprobe: bool = False,
        allow_downshift: bool = True,
    ) -> None:
        with self._lock:
            self.seq += 1
            payload = ipc_schema.build_ctrl_msg(
                job=self.job_name,
                seq=self.seq,
                target_bs=int(target_bs),
                reason=str(reason),
                allow_reprobe=bool(allow_reprobe),
                allow_downshift=bool(allow_downshift),
                scheduler_pid=self.sched_pid,
                token=self.sched_token,
            )
            tmp = f"{self.ctrl_path}.tmp.{os.getpid()}.{threading.get_ident()}"
            try:
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh)
                os.replace(tmp, self.ctrl_path)
            except OSError:
                pass

    def request_bs(
        self,
        target_bs: int,
        *,
        reason: str = "upshift",
        allow_reprobe: bool = False,
        allow_downshift: bool = True,
    ) -> int:
        with self._lock:
            t = max(self.min_bs, int(target_bs))
            if self.max_bs > 0:
                t = min(self.max_bs, t)
            if self.oom_cap_bs is not None and not allow_reprobe:
                t = min(t, max(self.min_bs, self.oom_cap_bs - 1))
            if t == self.cur_bs and self.pending_target is None:
                return self.cur_bs
            self._pending_is_downshift = t < self.cur_bs
            self.pending_target = t
            self._write_ctrl(
                t,
                reason=reason,
                allow_reprobe=allow_reprobe,
                allow_downshift=allow_downshift,
            )
            self.pending_seq = self.seq
            self.last_change_ts = time.time()
            return t

    def _reset_phase_metrics(self, *, clear_oom: bool = True, reset_steps: bool = False) -> None:
        with self._lock:
            self.bs_vram_samples.clear()
            self.bs_peak_vram.clear()
            self.bs_spd_samples.clear()
            self.bs_tps_samples.clear()
            self.last_tokens_per_sec = 0.0
            self.gen_tokens = 0
            self.decode_steps = 0
            self.sub_done = 0
            self.sub_total = 0
            self.sub_open = False
            self.sub_unit = ""
            self.phase_solo_ooms = 0
            self.last_live_bs = 0
            self.peak_live_bs = 0
            self.live_bs_reported = False
            self.last_total_items = 0
            self.last_active_tokens = 0
            self.token_budget_pauses = 0
            self.watermark_pauses = 0
            self.gpu_steps = 0
            self._last_ack_step = 0
            if reset_steps:
                self.step_count = 0
                self.pending_target = None
                self._pending_is_downshift = False
            if clear_oom and self.oom_cap_bs is not None:
                self.clear_oom_cap()

    def reset_task_telemetry(self) -> None:
        """Reset task-scoped progress/sub-progress/decode telemetry on chain task switch.

        Snapshots the current `ack.json` `(st_mtime_ns, st_size)` so `poll_ack()` ignores
        the previous task's stale `ack.json` until the new task writes a fresh ack.
        """
        with self._lock:
            self._reset_phase_metrics(clear_oom=False, reset_steps=False)
            self.last_phase = ""
            self.last_spd_s = None
            self._hb_base_done.clear()
            try:
                st = os.stat(self.ack_path)
                self._stale_ack_sig = (int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                self._stale_ack_sig = None

    def observe_heartbeat(self, hb: dict) -> None:
        """Update controller state from parsed `[step-hb]` stdout telemetry."""
        with self._lock:
            phase = str(hb.get("phase") or "")
            has_bs = "bs" in hb and int(hb.get("bs") or 0) > 0
            ack_active = os.path.isfile(self.ack_path)
            # Outer resumable progress heartbeats (e.g. `gate8_olmo_micro` with no `bs=`) interleave with
            # inner GPU batch phases (`g3micro_fused_short`). When `ack.json` is active, never let a non-bs
            # outer heartbeat clobber `last_phase`, wipe VRAM/OOM telemetry, or spoof `gpu_steps` from disk resume!
            if ack_active and not has_bs and self.last_phase and phase and phase != self.last_phase:
                return

            if phase and self.last_phase and phase != self.last_phase:
                clear_oom = bool(self.oom_cap_bs is not None and (self.oom_was_contention or self.oom_phase != phase))
                self._reset_phase_metrics(clear_oom=clear_oom, reset_steps=False)
            if phase:
                self.last_phase = phase
            done = int(hb.get("done") or 0)
            total = int(hb.get("total") or 0)
            spd = float(hb.get("spd_s") or 0.0) if "spd_s" in hb else 0.0
            phase_key = phase or self.last_phase or "_"
            if phase_key not in self._hb_base_done:
                # First heartbeat in a phase with spd==0.0 is typically a disk-resume snapshot, not a GPU step.
                self._hb_base_done[phase_key] = done if (spd <= 0.0 and not has_bs) else 0
            base_done = self._hb_base_done.get(phase_key, 0)
            real_done = max(0, done - base_done)
            if total > 0 and (has_bs or not ack_active):
                self.last_total_items = max(self.last_total_items, total)
            if real_done > 0 and (spd > 0.0 or has_bs):
                if done > self.step_count:
                    self.step_count = done
                if real_done > self.gpu_steps:
                    self.gpu_steps = real_done
            elif not ack_active and done > self.step_count and spd > 0.0:
                self.step_count = done
                self.gpu_steps = max(self.gpu_steps, real_done)

            if has_bs:
                bs = int(hb["bs"])
                self.peak_live_bs = max(self.peak_live_bs, bs)
                if not ack_active:
                    self.cur_bs = bs
                if self.pending_target is not None and bs == self.pending_target:
                    self.pending_target = None
                    self._pending_is_downshift = False
                if bs > self.proven_safe_bs and real_done >= 1:
                    self.proven_safe_bs = bs
            if spd > 0.0 and (has_bs or not ack_active):
                self.last_spd_s = spd
                # Avoid letting a partial tail wave (e.g. 6 leftover items at B24 -> 30/30)
                # overwrite steady-state per-bs throughput and falsely trip saturation.
                is_partial_tail = (
                    total > 0
                    and done == total
                    and self.cur_bs > 1
                    and total > self.cur_bs
                    and (total % self.cur_bs) != 0
                )
                if not is_partial_tail or self.cur_bs not in self.bs_spd_samples:
                    self.bs_spd_samples[self.cur_bs] = spd

    def poll_ack(self, *, lanes_on_card: int = 1, free_gb: float = 0.0) -> dict | None:
        """Read worker ack JSON (supporting both canonical `active_bs`/`oom_bs` and `batch_size`/`oom_ceiling`)."""
        if not os.path.isfile(self.ack_path):
            return None
        with self._lock:
            stale_sig = self._stale_ack_sig
        if stale_sig is not None:
            try:
                st = os.stat(self.ack_path)
                if (int(st.st_mtime_ns), int(st.st_size)) == stale_sig:
                    return None
                with self._lock:
                    self._stale_ack_sig = None
            except OSError:
                return None
        try:
            with open(self.ack_path, encoding="utf-8") as fh:
                raw_ack = json.load(fh)
        except (OSError, ValueError):
            return None
        if not isinstance(raw_ack, dict):
            return None
        parsed = ipc_schema.parse_ack_msg(raw_ack)
        if parsed is None:
            return None

        with self._lock:
            ack_cid = str(parsed.get("client_id") or "")
            if ack_cid:
                if self.client_id and ack_cid != self.client_id:
                    self.client_gen += 1
                    self._reset_phase_metrics(clear_oom=True, reset_steps=True)
                    self.max_bs = self._sched_max_bs
                    self.oom_count = 0
                    self.solo_ooms = 0
                    self.oom_phase = ""
                    self.oom_lanes = 1
                    self.oom_free_gb = 0.0
                    self.peak_active_tokens = 0
                    self.last_spd_s = None
                    self.last_ctrl_alert = ""
                    self.min_vram_gb = 0.0
                    self.torch_reserved_gb = 0.0
                    self.torch_allocated_gb = 0.0
                    self.dxgi_nonlocal_gb = 0.0
                    self.fixed_pool = False
                    self._hb_base_done.clear()
                    self.last_phase = ""
                    new_init = int(
                        parsed.get("initial_batch_size")
                        or parsed.get("active_bs")
                        or parsed.get("batch_size")
                        or self.min_bs
                    )
                    self.initial_bs = max(self.min_bs, new_init)
                    self.proven_safe_bs = max(self.min_bs, new_init)
                self.client_id = ack_cid

            phase = str(parsed.get("phase") or "")
            if phase and self.last_phase and phase != self.last_phase:
                self._reset_phase_metrics(clear_oom=True, reset_steps=False)
                self.pending_target = None
                self._pending_is_downshift = False
            if phase:
                self.last_phase = phase
            oom_val = parsed.get("oom_bs")
            ack_oom_cnt = int(parsed.get("oom_count") or 0)
            if oom_val and (ack_oom_cnt > self.oom_count or (ack_oom_cnt == 0 and self.oom_cap_bs != int(oom_val))):
                is_cont = bool(raw_ack.get("contention", False)) or int(lanes_on_card) > 1
                self.on_oom_stepdown(
                    int(oom_val),
                    contention=is_cont,
                    lanes_on_card=int(lanes_on_card),
                    free_gb=float(free_gb),
                    phase=str(parsed.get("oom_phase") or phase),
                    emit_ctrl=raw_ack.get("batch_size") is None,
                )
                if ack_oom_cnt > self.oom_count:
                    self.oom_count = ack_oom_cnt
            worker_max = int(parsed.get("max_batch_size") or 0)
            if worker_max > 0:
                self.max_bs = min(self._sched_max_bs, worker_max) if self._sched_max_bs > 0 else worker_max
            elif self._sched_max_bs > 0:
                self.max_bs = self._sched_max_bs
            else:
                self.max_bs = 0
            live_bs = int(parsed.get("live_bs") or 0)
            if bool(parsed.get("live_bs_reported")) or live_bs > 0:
                self.live_bs_reported = True
                self.last_live_bs = live_bs
            if live_bs > 0:
                self.peak_live_bs = max(self.peak_live_bs, live_bs)
            rem_items = int(parsed.get("remaining_items") or 0)
            if rem_items > 0:
                self.last_total_items = max(self.last_total_items, rem_items)
            act_toks = int(parsed.get("active_tokens") or 0)
            if act_toks > 0:
                self.last_active_tokens = act_toks
                self.peak_active_tokens = max(self.peak_active_tokens, act_toks)
            tp_cnt = int(parsed.get("token_budget_pauses") or 0)
            if tp_cnt > self.token_budget_pauses:
                self.token_budget_pauses = tp_cnt
            wp_cnt = int(parsed.get("watermark_pauses") or 0)
            if wp_cnt > self.watermark_pauses:
                self.watermark_pauses = wp_cnt

            # Schema v2 telemetry: tokens/sec, decode progress, sub-progress & allocator/DXGI spill counters
            tps_val = float(parsed.get("tokens_per_sec") or 0.0)
            if tps_val > 0.0:
                self.last_tokens_per_sec = tps_val
            gen_t = int(parsed.get("gen_tokens") or 0)
            if gen_t > 0:
                self.gen_tokens = max(self.gen_tokens, gen_t)
            dec_s = int(parsed.get("decode_steps") or 0)
            if dec_s > 0:
                self.decode_steps = max(self.decode_steps, dec_s)
            if "sub_done" in raw_ack or int(parsed.get("sub_done") or 0) > 0:
                self.sub_done = int(parsed.get("sub_done") or 0)
                self.sub_total = int(parsed.get("sub_total") or 0)
                self.sub_open = bool(parsed.get("sub_open", False))
                self.sub_unit = str(parsed.get("sub_unit") or "")
            tr_gb = float(parsed.get("torch_reserved_gb") or 0.0)
            ta_gb = float(parsed.get("torch_allocated_gb") or 0.0)
            dx_nl = float(parsed.get("dxgi_nonlocal_gb") or 0.0)
            if "torch_reserved_gb" in raw_ack or tr_gb > 0.0:
                self.torch_reserved_gb = tr_gb
            if "torch_allocated_gb" in raw_ack or ta_gb > 0.0:
                self.torch_allocated_gb = ta_gb
            if "dxgi_nonlocal_gb" in raw_ack or dx_nl > 0.0:
                self.dxgi_nonlocal_gb = dx_nl
            if "fixed_pool" in raw_ack or bool(parsed.get("fixed_pool")):
                self.fixed_pool = bool(parsed.get("fixed_pool", False))

            active = int(parsed.get("active_bs") or 0)
            ack_seq = int(parsed.get("ack_seq") or 0)
            if active > 0:
                if (
                    self.pending_target is not None
                    and ack_seq >= self.pending_seq
                    and self._pending_is_downshift
                    and active > self.pending_target
                ):
                    msg = (
                        f"[ALERT][CTRL_IGNORED_DOWNSHIFT] job={self.job_name} "
                        f"requested=B{self.pending_target} acked=B{active} "
                        f"(ack_seq={ack_seq} >= pending_seq={self.pending_seq})!"
                    )
                    self.last_ctrl_alert = msg
                    try:
                        print(runlog.paint(msg, "orange_red"), flush=True)
                    except Exception:
                        print(msg, flush=True)
                self.cur_bs = active
                if tps_val > 0.0:
                    self.bs_tps_samples[active] = tps_val
                if self.pending_target is not None and ack_seq >= self.pending_seq:
                    self.pending_target = None
                    self._pending_is_downshift = False
                    self.last_change_ts = time.time()
            step = int(parsed.get("step") or 0)
            if step > self._last_ack_step:
                self.gpu_steps += step - self._last_ack_step
                self._last_ack_step = step
            elif step < self._last_ack_step:
                self._last_ack_step = step
                if step > 0:
                    self.gpu_steps += step
            if step > self.step_count:
                self.step_count = step
            if self.cur_bs > self.proven_safe_bs and self.gpu_steps >= 1:
                self.proven_safe_bs = self.cur_bs
            return raw_ack

    def record_vram_sample(self, vram_gb: float) -> None:
        with self._lock:
            if vram_gb > 0 and self.cur_bs > 0:
                bs = int(self.cur_bs)
                val = float(vram_gb)
                # Latch min_vram_gb only after genuine GPU execution has started (avoids latching
                # ~0.6 GiB empty CUDA context before model weights finish loading).
                if (self.gpu_steps >= 1 or self.step_count >= 1) and val >= 0.5:
                    if self.min_vram_gb <= 0.0 or val < self.min_vram_gb:
                        self.min_vram_gb = val
                # Never poison OLS VRAM slope with an under-filled phase (e.g. 12 items running under cur_bs=64)
                if self.peak_live_bs > 0 and self.peak_live_bs < max(1, int(bs * 0.65)):
                    return
                prev_pk = self.bs_peak_vram.get(bs, 0.0)
                if val > prev_pk:
                    self.bs_peak_vram[bs] = val
                self.bs_vram_samples.append((bs, val))
                if len(self.bs_vram_samples) > 32:
                    self.bs_vram_samples = self.bs_vram_samples[-32:]

    def peak_vram_samples(self) -> list[tuple[int, float]]:
        """Return deduplicated `(bs, max_vram_gb)` high-water peaks for OLS projection."""
        with self._lock:
            peaks: dict[int, float] = dict(self.bs_peak_vram)
            for bs, val in self.bs_vram_samples:
                b = int(bs)
                v = float(val)
                if v > peaks.get(b, 0.0):
                    peaks[b] = v
            return sorted(peaks.items())

    def on_oom_stepdown(
        self,
        failed_bs: int,
        *,
        contention: bool = False,
        lanes_on_card: int = 1,
        free_gb: float = 0.0,
        phase: str = "",
        emit_ctrl: bool = True,
    ) -> int:
        """Record OOM ceiling & context, stepping down to a proven-safe or 1.5x intermediate bs."""
        with self._lock:
            fb = max(self.min_bs, int(failed_bs))
            self.oom_cap_bs = fb if self.oom_cap_bs is None else min(self.oom_cap_bs, fb)
            self.oom_was_contention = bool(contention or int(lanes_on_card) > 1)
            self.oom_lanes = max(1, int(lanes_on_card))
            self.oom_free_gb = float(free_gb)
            self.oom_phase = str(phase or self.last_phase)
            self.oom_count += 1
            if not self.oom_was_contention:
                self.solo_ooms += 1
                self.phase_solo_ooms += 1
            mid = int(round(self.proven_safe_bs * 1.5))
            if mid > self.proven_safe_bs and mid < fb:
                target = mid
            else:
                target = max(self.min_bs, min(self.proven_safe_bs, max(self.min_bs, fb // 2)))
            self.cur_bs = target
            self.pending_target = None
            self._pending_is_downshift = False
            if emit_ctrl:
                self._write_ctrl(target, reason=f"oom_rollback_from_{fb}", allow_downshift=True)
            self.last_change_ts = time.time()
            return target

    def clear_oom_cap(self) -> None:
        with self._lock:
            self.oom_cap_bs = None
            self.oom_was_contention = False

    def export_oom_context(self) -> dict[str, Any]:
        with self._lock:
            return {
                "oom_cap_bs": self.oom_cap_bs,
                "oom_phase": self.oom_phase,
                "oom_lanes": self.oom_lanes,
                "oom_free_gb": round(self.oom_free_gb, 2),
                "oom_count": self.oom_count,
                "solo_ooms": self.solo_ooms,
                "oom_was_contention": self.oom_was_contention,
            }

    def restore_oom_context(self, ctx: dict[str, Any] | None) -> None:
        if not isinstance(ctx, dict):
            return
        with self._lock:
            cap = ctx.get("oom_cap_bs")
            if cap is not None and int(cap) > 0:
                self.oom_cap_bs = int(cap)
            self.oom_phase = str(ctx.get("oom_phase") or "")
            self.oom_lanes = max(1, int(ctx.get("oom_lanes") or 1))
            self.oom_free_gb = float(ctx.get("oom_free_gb") or 0.0)
            self.oom_count = max(0, int(ctx.get("oom_count") or 0))
            self.solo_ooms = max(0, int(ctx.get("solo_ooms") or 0))
            self.oom_was_contention = bool(ctx.get("oom_was_contention", False))

    def cleanup(self) -> None:
        with self._lock:
            for p in (self.ctrl_path, self.ack_path):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except OSError:
                    pass


def _autoprof_hook_dir() -> str:
    return str(Path(__file__).resolve().parent.parent / "profiler" / "hook")


def _hf_model_is_locally_cached(model_id: str | None, env: dict[str, str] | None = None) -> bool:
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


def task_env(
    device: int | None = None,
    *,
    base: dict[str, str] | None = None,
    cpu: bool = False,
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
    worker_tmpdir: str | None = None,
    offline_if_cached: bool = False,
    model_hint: str | None = None,
    vram_budget_gb: float | None = None,
) -> dict[str, str]:
    """Construct isolated child process environment (GPU visibility, allocator hygiene, tmpdir, IPC, autoprof)."""
    env = dict(os.environ if base is None else base)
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
    if want_offline and _hf_model_is_locally_cached(model_hint, env):
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
    if os.name == "posix" and env.get("VR_DISABLE_MALLOC_HYGIENE", "0").strip() != "1":
        # Cap glibc per-thread malloc arenas and fix mmap threshold at 512 KiB so >=1 MiB
        # CPU tensor/state buffers unmap back to Linux immediately on free() instead of
        # ratcheting up to 32 MiB and pinning fragmented multi-GB heaps across tasks.
        env.setdefault("MALLOC_ARENA_MAX", "2")
        env.setdefault("MALLOC_MMAP_THRESHOLD_", "524288")
    if worker_tmpdir:
        td_s = os.path.abspath(str(worker_tmpdir))
        os.makedirs(td_s, exist_ok=True)
        env["TMPDIR"] = td_s
        env["TEMP"] = td_s
        env["TMP"] = td_s
        env["VR_WORKER_TMPDIR"] = td_s
    if not cpu:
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
        ack_s = f"{ctrl_s}.ack"
        env["VR_EVAL_BS_CTRL"] = ctrl_s
        env["VR_EVAL_BS_ACK"] = ack_s
    if sched_pid is not None and int(sched_pid) > 0:
        env["VR_SCHED_PID"] = str(int(sched_pid))
    if sched_token:
        env["VR_SCHED_TOKEN"] = str(sched_token)
    if sched_handshake_path:
        env["VR_SCHED_HANDSHAKE"] = str(sched_handshake_path)
    if nogo_signal_path:
        env[NOGO_SIGNAL_ENV] = str(nogo_signal_path)
    if nogo_job:
        env[NOGO_JOB_ENV] = str(nogo_job)
    if nogo_scope:
        env[NOGO_SCOPE_ENV] = str(nogo_scope)
    if nogo_group:
        env[NOGO_GROUP_ENV] = str(nogo_group)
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
    return env


def _kill_proc_tree(proc: subprocess.Popen) -> None:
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


def run_one(
    name: str,
    cmd: str,
    log_dir: str,
    timeout_s: float,
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    step_timeout_s: float = 0.0,
    eta_overrun_ratio: float = 0.0,
    eval_ctrl: EvalBatchController | None = None,
    on_heartbeat: Callable[[str, dict], None] | None = None,
    on_graph_mode: Callable[[str, str], None] | None = None,
    on_chain_task: Callable[[str, int, int, str, bool], None] | None = None,
    on_pid: Callable[[str, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    ram_recycle_event: threading.Event | None = None,
) -> tuple[str, bool, float, str, int, int]:
    """Execute one job subprocess, streaming logs, watching `[step-hb]`, timeouts, and deadlines.

    Returns `(name, ok, elapsed_s, log_path, pid, returncode)`.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}.log")
    t0 = time.monotonic()

    if should_stop_for_deadline():
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"[vr-par] skipped before launch: session deadline reached (rc={DEADLINE_EXIT_CODE})\n")
        return name, False, 0.0, log_path, 0, DEADLINE_EXIT_CODE

    eff_timeout = effective_job_timeout_s(timeout_s) or float(timeout_s or 0.0)
    eta_guard = (
        EtaOverrunGuard(timeout_s=eff_timeout, ratio=eta_overrun_ratio)
        if (eta_overrun_ratio > 0 and eff_timeout > 0)
        else None
    )

    popen_kw: dict[str, Any] = {
        "shell": True,
        "cwd": cwd,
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
    pid = int(proc.pid or 0)
    if on_pid is not None and pid > 0:
        try:
            on_pid(name, pid)
        except Exception:
            pass
    last_hb_ts = time.monotonic()
    last_output_ts = last_hb_ts
    abort_note: list[str] = []
    abort_rc: list[int] = []
    reader_done = threading.Event()

    def _reader() -> None:
        nonlocal last_hb_ts, last_output_ts
        seen_alerts: set[str] = set()
        try:
            is_retry_log = os.path.isfile(log_path) and os.path.getsize(log_path) > 0
            with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
                if is_retry_log:
                    lf.write(f"\n===== [vr-par] RETRY ATTEMPT {name} =====\n")
                    lf.flush()
                assert proc.stdout is not None
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    now_m = time.monotonic()
                    last_output_ts = now_m
                    plain_line = _ANSI_ESC_RE.sub("", line).strip()
                    if "[ALERT]" in plain_line:
                        if plain_line and plain_line not in seen_alerts:
                            seen_alerts.add(plain_line)
                            try:
                                from velarun.logging import runlog as _rl

                                msg_s = _rl.wrap_line(
                                    _rl.paint(f"[vr-par] {name}: {plain_line}", "orange_red")
                                )
                                print(msg_s, flush=True)
                            except Exception:
                                print(f"[vr-par] {name}: {plain_line}", flush=True)
                    elif "[NO-GO]" in plain_line:
                        if plain_line and plain_line not in seen_alerts:
                            seen_alerts.add(plain_line)
                            try:
                                from velarun.logging import runlog as _rl

                                msg_s = _rl.wrap_line(
                                    _rl.paint(f"[vr-par] {name}: {plain_line}", "yellow")
                                )
                                print(msg_s, flush=True)
                            except Exception:
                                print(f"[vr-par] {name}: {plain_line}", flush=True)
                    elif "[StartupProfile]" in plain_line or "[celeris] init=" in plain_line:
                        # Detailed startup timings stay in `<job>.log`; only alert the main console
                        # on abnormal slowness (or when `VR_VERBOSE_STARTUP=1` is explicitly enabled).
                        verbose_st = os.environ.get("VR_VERBOSE_STARTUP", "").strip().lower() in (
                            "1",
                            "true",
                            "yes",
                        )
                        if verbose_st:
                            if plain_line and plain_line not in seen_alerts:
                                seen_alerts.add(plain_line)
                                try:
                                    from velarun.logging import runlog as _rl

                                    msg_s = _rl.wrap_line(
                                        _rl.paint(f"[vr-par] {name}: {plain_line}", "dim")
                                    )
                                    print(msg_s, flush=True)
                                except Exception:
                                    print(f"[vr-par] {name}: {plain_line}", flush=True)
                        else:
                            m_sec = _STARTUP_SEC_RE.search(plain_line)
                            if m_sec:
                                try:
                                    dt_val = float(m_sec.group(1))
                                except ValueError:
                                    dt_val = 0.0
                                is_init = "[celeris] init=" in plain_line
                                env_key = "VR_SLOW_INIT_SEC" if is_init else "VR_SLOW_STARTUP_SEC"
                                def_thr = 45.0 if is_init else 180.0
                                try:
                                    thr_s = float(os.environ.get(env_key, "") or def_thr)
                                except ValueError:
                                    thr_s = def_thr
                                if thr_s > 0.0 and dt_val >= thr_s:
                                    kind = "celeris init" if is_init else "startup"
                                    dedup_k = f"slow:{kind}:{int(dt_val)}"
                                    if dedup_k not in seen_alerts:
                                        seen_alerts.add(dedup_k)
                                        log_bn = os.path.basename(log_path)
                                        warn_txt = (
                                            f"[vr-par] {name}: [WARN] slow {kind} "
                                            f"({dt_val:.1f}s >= {thr_s:.0f}s) — details in {log_bn}"
                                        )
                                        try:
                                            from velarun.logging import runlog as _rl

                                            print(_rl.wrap_line(_rl.paint(warn_txt, "yellow")), flush=True)
                                        except Exception:
                                            print(warn_txt, flush=True)
                    elif "[celeris]" in plain_line:
                        m_dg = _CELERIS_DOWNGRADE_MODE_RE.search(plain_line)
                        if m_dg:
                            new_gm = m_dg.group(1).lower()
                            if on_graph_mode is not None:
                                try:
                                    on_graph_mode(name, new_gm)
                                except Exception:
                                    pass
                            if plain_line not in seen_alerts:
                                seen_alerts.add(plain_line)
                                try:
                                    from velarun.logging import runlog as _rl

                                    msg_s = _rl.wrap_line(
                                        _rl.paint_graph_mode(new_gm, text=f"[vr-par] {name}: {plain_line}")
                                    )
                                    print(msg_s, flush=True)
                                except Exception:
                                    print(f"[vr-par] {name}: {plain_line}", flush=True)
                        else:
                            m_pm = _CELERIS_PLAN_MODE_RE.search(plain_line)
                            if m_pm:
                                gm = m_pm.group(1).lower()
                                if on_graph_mode is not None:
                                    try:
                                        on_graph_mode(name, gm)
                                    except Exception:
                                        pass
                                dedup_k = f"gm:{gm}:{plain_line[:80]}"
                                if dedup_k not in seen_alerts:
                                    seen_alerts.add(dedup_k)
                                    try:
                                        from velarun.logging import runlog as _rl

                                        msg_s = _rl.wrap_line(
                                            _rl.paint_graph_mode(gm, text=f"[vr-par] {name}: {plain_line}")
                                        )
                                        print(msg_s, flush=True)
                                    except Exception:
                                        print(f"[vr-par] {name}: {plain_line}", flush=True)
                            elif any(
                                tag in plain_line
                                for tag in ("[BYPASS]", "[INTERVENTION]", "[AUDIT]")
                            ):
                                if plain_line not in seen_alerts:
                                    seen_alerts.add(plain_line)
                                    try:
                                        from velarun.logging import runlog as _rl

                                        c_tag = "yellow" if ("[BYPASS]" in plain_line or "custom_prefill_only=True" in plain_line) else "cyan"
                                        print(
                                            _rl.wrap_line(_rl.paint(f"[vr-par] {name}: {plain_line}", c_tag)),
                                            flush=True,
                                        )
                                    except Exception:
                                        print(f"[vr-par] {name}: {plain_line}", flush=True)
                    elif any(tag in plain_line for tag in ("[FidelityAudit]", "[BypassAudit]", "[BYPASS]", "[INTERVENTION]", "[AUDIT]")):
                        if plain_line and plain_line not in seen_alerts:
                            seen_alerts.add(plain_line)
                            try:
                                from velarun.logging import runlog as _rl

                                c_tag = "yellow" if ("[BYPASS]" in plain_line or "[BypassAudit]" in plain_line or "custom_prefill_only=True" in plain_line) else "cyan"
                                print(
                                    _rl.wrap_line(_rl.paint(f"[vr-par] {name}: {plain_line}", c_tag)),
                                    flush=True,
                                )
                            except Exception:
                                print(f"[vr-par] {name}: {plain_line}", flush=True)
                    elif "[prefetch] downloading " in plain_line or "[prefetch] model " in plain_line:
                        # Dark Cockpit: suppress instant local cache hits (`ready (0.0s)` / `< 1.0s`)
                        # unless `VR_VERBOSE_STARTUP=1`; still surface active downloads & real >=1s finishes.
                        _suppress_pf = False
                        if "[prefetch] downloading " not in plain_line and "ready (" in plain_line:
                            _m_pf_s = re.search(r"ready\s*\(([0-9]+(?:\.[0-9]+)?)s\)", plain_line)
                            if _m_pf_s and float(_m_pf_s.group(1)) < 1.0:
                                _verbose_pf = os.environ.get("VR_VERBOSE_STARTUP", "").strip().lower() in ("1", "true", "yes")
                                _suppress_pf = not _verbose_pf
                        if not _suppress_pf and plain_line and plain_line not in seen_alerts:
                            seen_alerts.add(plain_line)
                            try:
                                from velarun.logging import runlog as _rl

                                color = "green" if "ready (" in plain_line else "cyan"
                                msg_s = _rl.wrap_line(
                                    _rl.paint(f"[vr-par] {name}: {plain_line}", color)
                                )
                                print(msg_s, flush=True)
                            except Exception:
                                print(f"[vr-par] {name}: {plain_line}", flush=True)
                    if on_chain_task is not None and ("ResidentWorker]" in plain_line or "IsolatedRunner]" in plain_line):
                        m_ct = _CHAIN_TASK_RE.search(plain_line)
                        if m_ct:
                            try:
                                on_chain_task(name, int(m_ct.group(1)), int(m_ct.group(2)), str(m_ct.group(3)), False)
                            except Exception:
                                pass
                        else:
                            m_cf = _CHAIN_FAIL_RE.search(plain_line)
                            if m_cf:
                                try:
                                    on_chain_task(name, 0, 0, str(m_cf.group(1)), True)
                                except Exception:
                                    pass
                    hb = parse_step_hb(line)
                    if hb is not None:
                        last_hb_ts = now_m
                        if eval_ctrl is not None:
                            eval_ctrl.observe_heartbeat(hb)
                        if on_heartbeat is not None:
                            try:
                                on_heartbeat(name, hb)
                            except Exception:
                                pass
                        if eta_guard is not None:
                            reason = eta_guard.observe(hb, elapsed_s=now_m - t0)
                            if reason and not abort_note:
                                abort_note.append(f"[vr-par] aborting {name}: {reason}")
                                abort_rc.append(124)
                                _kill_proc_tree(proc)
                                break
        finally:
            reader_done.set()

    rt = threading.Thread(target=_reader, daemon=True)
    rt.start()

    while proc.poll() is None:
        now_m = time.monotonic()
        elapsed = now_m - t0
        if cancel_event is not None and cancel_event.is_set():
            abort_note.append(f"[vr-par] cancelled {name}")
            abort_rc.append(130)
            _kill_proc_tree(proc)
            break
        if ram_recycle_event is not None and ram_recycle_event.is_set():
            abort_note.append(
                f"[vr-par] Host-RAM watchdog recycling {name} cleanly before OOM-kill (rc={RAM_PRESSURE_RECYCLE_EXIT_CODE})"
            )
            abort_rc.append(RAM_PRESSURE_RECYCLE_EXIT_CODE)
            _kill_proc_tree(proc)
            break
        if should_stop_for_deadline():
            abort_note.append(f"[vr-par] stopping {name}: session deadline reached (rc={DEADLINE_EXIT_CODE})")
            abort_rc.append(DEADLINE_EXIT_CODE)
            _kill_proc_tree(proc)
            break
        if eff_timeout > 0 and elapsed > eff_timeout:
            abort_note.append(f"[vr-par] timeout {name}: exceeded {eff_timeout:.0f}s")
            abort_rc.append(124)
            _kill_proc_tree(proc)
            break
        if step_timeout_s > 0:
            idle_s = now_m - max(last_hb_ts, last_output_ts)
            if idle_s > float(step_timeout_s):
                abort_note.append(f"[vr-par] step timeout {name}: silent for {idle_s:.0f}s > {step_timeout_s:.0f}s")
                abort_rc.append(124)
                _kill_proc_tree(proc)
                break
        # Note: `eval_ctrl.poll_ack()` is owned exclusively by `manage_dyn_eval_bs()` so
        # `oom_free_gb` and `lanes_on_card` are never poisoned from this watcher thread.
        wait_s = 1.0
        if eff_timeout > 0:
            wait_s = min(wait_s, max(0.05, eff_timeout - elapsed))
        if step_timeout_s > 0:
            wait_s = min(wait_s, max(0.05, float(step_timeout_s) - (now_m - max(last_hb_ts, last_output_ts))))
        try:
            proc.wait(timeout=wait_s)
            break
        except subprocess.TimeoutExpired:
            pass

    rt.join(timeout=5.0)
    rc = abort_rc[0] if abort_rc else int(proc.returncode if proc.returncode is not None else 1)
    if abort_note:
        try:
            with open(log_path, "a", encoding="utf-8") as lf:
                for note in abort_note:
                    lf.write(note + "\n")
        except OSError:
            pass
    elapsed_s = round(time.monotonic() - t0, 3)
    return name, (rc == 0), elapsed_s, log_path, pid, rc
