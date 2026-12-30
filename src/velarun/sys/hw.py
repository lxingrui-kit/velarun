"""Single Source of Truth for GPU, Host RAM (cgroup v1/v2), RSS, Disk, and CPU telemetry."""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import threading
from typing import Any

_UUID_TO_IDX_CACHE: dict[str, int] | None = None
_UUID_CACHE_LOCK = threading.Lock()


def _nvml_mod() -> Any:
    from velarun.scheduler import _nvml

    return _nvml


def gpus() -> list[tuple[int, str, float]]:
    """Return `[(gpu_idx, gpu_name, total_vram_gb), ...]` respecting `CUDA_VISIBLE_DEVICES`."""
    nv = _nvml_mod().nvml_gpus()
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
    nv = _nvml_mod().nvml_gpu_used()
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
    nv = _nvml_mod().nvml_gpu_util()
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
    nv = _nvml_mod().nvml_gpu_metrics()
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
            rec: dict[str, float] = {
                "used_gb": round(float(parts[1]) / 1024.0, 3),
                "total_gb": round(float(parts[2]) / 1024.0, 3),
                "gpu_util_pct": float(parts[3]),
                "mem_util_pct": float(parts[4]),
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
    nv = _nvml_mod().nvml_smi_apps()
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


def process_rss_gb(pid: int | None = None) -> float:
    """Return current (or `pid`) process resident Host RAM (RSS) in GiB with zero external deps."""
    target_pid = os.getpid() if pid is None else int(pid)
    if target_pid <= 0:
        return 0.0
    if sys.platform.startswith("linux"):
        status_p = "/proc/self/status" if pid is None else f"/proc/{target_pid}/status"
        try:
            with open(status_p, encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    if ln.startswith("VmRSS:"):
                        return round(int(ln.split()[1]) / (1024.0 * 1024.0), 4)
        except (OSError, ValueError, IndexError):
            pass
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class _PMC_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

            close_needed = False
            if pid is None or target_pid == os.getpid():
                handle = k32.GetCurrentProcess()
            else:
                handle = k32.OpenProcess(0x1000 | 0x0010, False, target_pid)
                if not handle:
                    handle = k32.OpenProcess(0x1000, False, target_pid)
                close_needed = bool(handle)
            if handle:
                try:
                    pmc = _PMC_EX()
                    pmc.cb = ctypes.sizeof(pmc)
                    if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                        return round(float(pmc.WorkingSetSize) / float(1024 ** 3), 4)
                finally:
                    if close_needed:
                        k32.CloseHandle(handle)
        except Exception:
            pass
    try:
        import psutil  # type: ignore[import-not-found]

        return round(float(psutil.Process(target_pid).memory_info().rss) / float(1024 ** 3), 4)
    except Exception:
        return 0.0


def process_rss_bytes_fast() -> int:
    """Best-effort fast (<0.05 ms) current process RSS in bytes (0 if unavailable)."""
    if os.name == "posix":
        try:
            with open("/proc/self/statm", encoding="ascii") as fh:
                parts = fh.read().split()
            if len(parts) >= 2:
                return int(parts[1]) * int(os.sysconf("SC_PAGE_SIZE"))
        except Exception:
            return 0
    gb = process_rss_gb()
    return int(gb * float(1024 ** 3)) if gb > 0.0 else 0


def pid_rss_gb(pid: int) -> float:
    """Return resident Host RAM (GiB) of process `pid` cross-platform (0.0 if unavailable)."""
    if int(pid or 0) <= 0:
        return 0.0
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
    """Return available disk space (GiB) at `path` (walking up non-existent parent dirs)."""
    probe = path or os.getcwd()
    try:
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        return round(shutil.disk_usage(probe or ".").free / (1024.0 ** 3), 2)
    except OSError:
        return 999.0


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
            eff_floor = max(eff_floor, min(1.4, tot * 0.14))
        else:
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


__all__ = [
    "cpu_load",
    "cpu_quota",
    "disk_avail_gb",
    "dynamic_ram_reserve_gb",
    "dynamic_vram_reserve_gb",
    "gpu_metrics",
    "gpu_total",
    "gpu_used",
    "gpu_util",
    "gpus",
    "host_avail_ram_gb",
    "pid_rss_gb",
    "proc_tree_rss_gb",
    "process_rss_bytes_fast",
    "process_rss_gb",
    "sid_of",
    "sid_rss_gb",
    "smi_apps",
]
