"""Zero-dependency ctypes NVML backend and Windows DXGI WDDM VRAM telemetry helper.

Provides sub-millisecond, zero-subprocess-fork GPU discovery and telemetry via
`nvml.dll` (Windows) / `libnvidia-ml.so.1` (Linux) using Python's stdlib `ctypes`
only (zero external pip dependencies). Returns `None` cleanly whenever NVML or
DXGI is unavailable so callers can transparently fall back to `nvidia-smi`.
"""
from __future__ import annotations

import atexit
import ctypes
import os
import threading
from typing import Any

_NVML_SUCCESS = 0
_NVML_ERROR_INSUFFICIENT_SIZE = 7
_NVML_VALUE_NOT_AVAILABLE_ULL = (1 << 64) - 1
_GIB = float(1024 ** 3)

_LOCK = threading.RLock()
_NVML_INITIALIZED = False
_NVML_FAILED = False
_NVML_LIB: ctypes.CDLL | None = None
_NVML_HANDLES: list[tuple[int, ctypes.c_void_p]] = []
_CACHED_ALL_GPUS: list[tuple[int, str, float]] | None = None
_ATEXIT_REGISTERED = False

# Bound function pointers (populated on init)
_fn_shutdown: Any = None
_fn_get_mem: Any = None
_fn_get_util: Any = None
_fn_get_power: Any = None
_fn_get_procs: Any = None
_fn_procs_v2_struct: bool = True

# Windows DXGI cached adapter state
_DXGI_LOCK = threading.RLock()
_DXGI_INITIALIZED = False
_DXGI_FAILED = False
_DXGI_ADAPTER3_PTR: ctypes.c_void_p | None = None
_DXGI_QUERY_FN: Any = None
_DXGI_RELEASE_FN: Any = None


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class _NvmlProcessInfoV1(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
    ]


class _NvmlProcessInfoV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


def _load_nvml_library() -> ctypes.CDLL | None:
    if os.name == "nt":
        sysroot = os.environ.get("SystemRoot", r"C:\Windows")
        progfiles = os.environ.get("ProgramFiles", r"C:\Program Files")
        candidates = [
            "nvml.dll",
            os.path.join(sysroot, "System32", "nvml.dll"),
            os.path.join(progfiles, "NVIDIA Corporation", "NVSMI", "nvml.dll"),
        ]
    else:
        candidates = [
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
            "/usr/local/nvidia/lib64/libnvidia-ml.so.1",
        ]
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


def _get_symbol(lib: ctypes.CDLL, *names: str) -> Any:
    for name in names:
        fn = getattr(lib, name, None)
        if fn is not None:
            return fn
    return None


def _shutdown_all() -> None:
    global _NVML_INITIALIZED, _NVML_LIB, _NVML_HANDLES, _CACHED_ALL_GPUS
    global _DXGI_INITIALIZED, _DXGI_ADAPTER3_PTR, _DXGI_QUERY_FN, _DXGI_RELEASE_FN
    with _LOCK:
        if _NVML_INITIALIZED and _fn_shutdown is not None:
            try:
                _fn_shutdown()
            except Exception:
                pass
        _NVML_INITIALIZED = False
        _NVML_LIB = None
        _NVML_HANDLES = []
        _CACHED_ALL_GPUS = None
    with _DXGI_LOCK:
        if _DXGI_ADAPTER3_PTR is not None and _DXGI_RELEASE_FN is not None:
            try:
                _DXGI_RELEASE_FN(_DXGI_ADAPTER3_PTR)
            except Exception:
                pass
        _DXGI_ADAPTER3_PTR = None
        _DXGI_QUERY_FN = None
        _DXGI_RELEASE_FN = None
        _DXGI_INITIALIZED = False


def _ensure_nvml() -> bool:
    global _NVML_INITIALIZED, _NVML_FAILED, _NVML_LIB, _NVML_HANDLES, _CACHED_ALL_GPUS
    global _ATEXIT_REGISTERED, _fn_shutdown, _fn_get_mem, _fn_get_util, _fn_get_power
    global _fn_get_procs, _fn_procs_v2_struct

    if _NVML_INITIALIZED:
        return True
    if _NVML_FAILED:
        return False

    with _LOCK:
        if _NVML_INITIALIZED:
            return True
        if _NVML_FAILED:
            return False

        lib = _load_nvml_library()
        if lib is None:
            _NVML_FAILED = True
            return False

        fn_init = _get_symbol(lib, "nvmlInit_v2", "nvmlInit")
        fn_shutdown = _get_symbol(lib, "nvmlShutdown")
        fn_count = _get_symbol(lib, "nvmlDeviceGetCount_v2", "nvmlDeviceGetCount")
        fn_handle = _get_symbol(lib, "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex")
        fn_name = _get_symbol(lib, "nvmlDeviceGetName")
        fn_mem = _get_symbol(lib, "nvmlDeviceGetMemoryInfo")
        fn_util = _get_symbol(lib, "nvmlDeviceGetUtilizationRates")
        fn_power = _get_symbol(lib, "nvmlDeviceGetPowerUsage")

        if not (fn_init and fn_count and fn_handle and fn_mem):
            _NVML_FAILED = True
            return False

        fn_init.argtypes = []
        fn_init.restype = ctypes.c_uint
        if fn_shutdown is not None:
            fn_shutdown.argtypes = []
            fn_shutdown.restype = ctypes.c_uint
        fn_count.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        fn_count.restype = ctypes.c_uint
        fn_handle.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        fn_handle.restype = ctypes.c_uint
        if fn_name is not None:
            fn_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
            fn_name.restype = ctypes.c_uint
        fn_mem.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
        fn_mem.restype = ctypes.c_uint
        if fn_util is not None:
            fn_util.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization)]
            fn_util.restype = ctypes.c_uint
        if fn_power is not None:
            fn_power.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
            fn_power.restype = ctypes.c_uint

        fn_procs = _get_symbol(
            lib,
            "nvmlDeviceGetComputeRunningProcesses_v3",
            "nvmlDeviceGetComputeRunningProcesses_v2",
        )
        procs_v2 = True
        if fn_procs is None:
            fn_procs = _get_symbol(lib, "nvmlDeviceGetComputeRunningProcesses")
            procs_v2 = False
        if fn_procs is not None:
            fn_procs.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p]
            fn_procs.restype = ctypes.c_uint

        try:
            rc = int(fn_init())
        except Exception:
            _NVML_FAILED = True
            return False
        if rc != _NVML_SUCCESS:
            _NVML_FAILED = True
            return False

        count = ctypes.c_uint(0)
        if int(fn_count(ctypes.byref(count))) != _NVML_SUCCESS:
            if fn_shutdown is not None:
                try:
                    fn_shutdown()
                except Exception:
                    pass
            _NVML_FAILED = True
            return False

        handles: list[tuple[int, ctypes.c_void_p]] = []
        rows: list[tuple[int, str, float]] = []
        name_buf = ctypes.create_string_buffer(128)
        mem = _NvmlMemory()
        for idx in range(int(count.value)):
            h = ctypes.c_void_p()
            if int(fn_handle(idx, ctypes.byref(h))) != _NVML_SUCCESS:
                continue
            gname = f"GPU-{idx}"
            if fn_name is not None and int(fn_name(h, name_buf, len(name_buf))) == _NVML_SUCCESS:
                try:
                    gname = name_buf.value.decode("utf-8", errors="replace").strip() or gname
                except Exception:
                    pass
            tot_gb = 0.0
            if int(fn_mem(h, ctypes.byref(mem))) == _NVML_SUCCESS:
                tot_gb = round(float(mem.total) / _GIB, 2)
            handles.append((idx, h))
            rows.append((idx, gname, tot_gb))

        _NVML_LIB = lib
        _NVML_HANDLES = handles
        _CACHED_ALL_GPUS = rows
        _fn_shutdown = fn_shutdown
        _fn_get_mem = fn_mem
        _fn_get_util = fn_util
        _fn_get_power = fn_power
        _fn_get_procs = fn_procs
        _fn_procs_v2_struct = procs_v2
        _NVML_INITIALIZED = True
        if not _ATEXIT_REGISTERED:
            atexit.register(_shutdown_all)
            _ATEXIT_REGISTERED = True
        return True


def nvml_available() -> bool:
    """Return True if NVML loaded and initialized cleanly via ctypes."""
    return _ensure_nvml()


def nvml_gpus() -> list[tuple[int, str, float]] | None:
    """Return `[(gpu_idx, gpu_name, total_vram_gb), ...]` respecting `CUDA_VISIBLE_DEVICES` (cached)."""
    if not _ensure_nvml():
        return None
    with _LOCK:
        rows = list(_CACHED_ALL_GPUS or ())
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


def nvml_gpu_used() -> dict[int, float] | None:
    """Return `{gpu_idx: used_vram_gb}` via direct NVML call (<0.5ms, zero fork)."""
    if not _ensure_nvml():
        return None
    out: dict[int, float] = {}
    mem = _NvmlMemory()
    with _LOCK:
        if not _NVML_INITIALIZED or _fn_get_mem is None:
            return None
        for idx, handle in _NVML_HANDLES:
            try:
                if int(_fn_get_mem(handle, ctypes.byref(mem))) == _NVML_SUCCESS:
                    out[idx] = round(float(mem.used) / _GIB, 3)
            except Exception:
                continue
    return out


def nvml_gpu_util() -> dict[int, float] | None:
    """Return `{gpu_idx: sm_util_pct}` via direct NVML call (<0.5ms, zero fork)."""
    if not _ensure_nvml():
        return None
    out: dict[int, float] = {}
    util = _NvmlUtilization()
    with _LOCK:
        if not _NVML_INITIALIZED or _fn_get_util is None:
            return None
        for idx, handle in _NVML_HANDLES:
            try:
                if int(_fn_get_util(handle, ctypes.byref(util))) == _NVML_SUCCESS:
                    out[idx] = float(util.gpu)
            except Exception:
                continue
    return out


def nvml_gpu_metrics() -> dict[int, dict[str, float]] | None:
    """Return `{gpu_idx: {used_gb, total_gb, gpu_util_pct, mem_util_pct, power_w}}` via NVML."""
    if not _ensure_nvml():
        return None
    out: dict[int, dict[str, float]] = {}
    mem = _NvmlMemory()
    util = _NvmlUtilization()
    pwr = ctypes.c_uint(0)
    with _LOCK:
        if not _NVML_INITIALIZED or _fn_get_mem is None:
            return None
        for idx, handle in _NVML_HANDLES:
            try:
                if int(_fn_get_mem(handle, ctypes.byref(mem))) != _NVML_SUCCESS:
                    continue
                rec: dict[str, float] = {
                    "used_gb": round(float(mem.used) / _GIB, 3),
                    "total_gb": round(float(mem.total) / _GIB, 3),
                }
                if _fn_get_util is not None and int(_fn_get_util(handle, ctypes.byref(util))) == _NVML_SUCCESS:
                    rec["gpu_util_pct"] = float(util.gpu)
                    rec["mem_util_pct"] = float(util.memory)
                else:
                    rec["gpu_util_pct"] = 0.0
                    rec["mem_util_pct"] = 0.0
                if _fn_get_power is not None and int(_fn_get_power(handle, ctypes.byref(pwr))) == _NVML_SUCCESS:
                    rec["power_w"] = round(float(pwr.value) / 1000.0, 2)
                out[idx] = rec
            except Exception:
                continue
    return out


def nvml_smi_apps() -> dict[int, tuple[int, float]] | None:
    """Return `{pid: (gpu_idx, used_vram_gb)}` via `nvmlDeviceGetComputeRunningProcesses_v3/_v2`."""
    if not _ensure_nvml():
        return None
    out: dict[int, tuple[int, float]] = {}
    proc_cls = _NvmlProcessInfoV2 if _fn_procs_v2_struct else _NvmlProcessInfoV1
    with _LOCK:
        if not _NVML_INITIALIZED or _fn_get_procs is None:
            return None
        for idx, handle in _NVML_HANDLES:
            try:
                count = ctypes.c_uint(32)
                buf = (proc_cls * count.value)()
                rc = int(_fn_get_procs(handle, ctypes.byref(count), ctypes.byref(buf)))
                if rc == _NVML_ERROR_INSUFFICIENT_SIZE and count.value > 0:
                    cap = int(count.value) + 8
                    count = ctypes.c_uint(cap)
                    buf = (proc_cls * cap)()
                    rc = int(_fn_get_procs(handle, ctypes.byref(count), ctypes.byref(buf)))
                if rc != _NVML_SUCCESS:
                    continue
                for i in range(int(count.value)):
                    item = buf[i]
                    pid = int(item.pid)
                    if pid <= 0:
                        continue
                    raw_bytes = int(item.usedGpuMemory)
                    # NVML_VALUE_NOT_AVAILABLE on WDDM / MIG reports 0xFFFFFFFFFFFFFFFF
                    used_gb = 0.0 if (raw_bytes == _NVML_VALUE_NOT_AVAILABLE_ULL or raw_bytes >= (1 << 62)) else round(float(raw_bytes) / _GIB, 3)
                    out[pid] = (idx, used_gb)
            except Exception:
                continue
    return out


# ---------------------------------------------------------------------------
# Windows DXGI IDXGIAdapter3::QueryVideoMemoryInfo (~8 us WDDM spill sensor)
# ---------------------------------------------------------------------------

class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _LUID(ctypes.Structure):
    _fields_ = [
        ("LowPart", ctypes.c_uint32),
        ("HighPart", ctypes.c_int32),
    ]


class _DXGIAdapterDesc1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint32),
        ("DeviceId", ctypes.c_uint32),
        ("SubSysId", ctypes.c_uint32),
        ("Revision", ctypes.c_uint32),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", ctypes.c_uint32),
    ]


class _DXGIQueryVideoMemoryInfo(ctypes.Structure):
    _fields_ = [
        ("Budget", ctypes.c_uint64),
        ("CurrentUsage", ctypes.c_uint64),
        ("AvailableForReservation", ctypes.c_uint64),
        ("CurrentReservation", ctypes.c_uint64),
    ]


def _make_guid(d1: int, d2: int, d3: int, d4: bytes) -> _GUID:
    return _GUID(d1, d2, d3, (ctypes.c_ubyte * 8)(*d4))


def _vtable_fn(com_ptr: ctypes.c_void_p, slot: int, restype: Any, *argtypes: Any) -> Any:
    vtable = ctypes.cast(com_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn_addr = vtable[slot]
    proto = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return proto(fn_addr)


def _ensure_dxgi_adapter3() -> bool:
    global _DXGI_INITIALIZED, _DXGI_FAILED, _DXGI_ADAPTER3_PTR
    global _DXGI_QUERY_FN, _DXGI_RELEASE_FN, _ATEXIT_REGISTERED

    if os.name != "nt":
        return False
    if _DXGI_INITIALIZED:
        return True
    if _DXGI_FAILED:
        return False

    with _DXGI_LOCK:
        if _DXGI_INITIALIZED:
            return True
        if _DXGI_FAILED:
            return False

        try:
            dxgi = ctypes.WinDLL("dxgi.dll")
            create_factory1 = dxgi.CreateDXGIFactory1
            create_factory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
            create_factory1.restype = ctypes.c_long

            # IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
            iid_factory1 = _make_guid(0x770AAE78, 0xF26F, 0x4DBA, bytes([0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87]))
            # IID_IDXGIAdapter3 = {645967A4-1392-4310-A798-8053CE3E93FD}
            iid_adapter3 = _make_guid(0x645967A4, 0x1392, 0x4310, bytes([0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD]))

            factory_ptr = ctypes.c_void_p()
            hr = int(create_factory1(ctypes.byref(iid_factory1), ctypes.byref(factory_ptr)))
            if hr < 0 or not factory_ptr.value:
                _DXGI_FAILED = True
                return False

            factory_release = _vtable_fn(factory_ptr, 2, ctypes.c_uint32)
            enum_adapters1 = _vtable_fn(factory_ptr, 12, ctypes.c_long, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))

            chosen_a3: ctypes.c_void_p | None = None
            fallback_a3: ctypes.c_void_p | None = None
            idx = 0
            try:
                while True:
                    adapter1_ptr = ctypes.c_void_p()
                    hr_enum = int(enum_adapters1(factory_ptr, idx, ctypes.byref(adapter1_ptr)))
                    idx += 1
                    if hr_enum < 0 or not adapter1_ptr.value:
                        break
                    a1_release = _vtable_fn(adapter1_ptr, 2, ctypes.c_uint32)
                    a1_qi = _vtable_fn(adapter1_ptr, 0, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
                    a1_desc = _vtable_fn(adapter1_ptr, 10, ctypes.c_long, ctypes.POINTER(_DXGIAdapterDesc1))
                    try:
                        desc = _DXGIAdapterDesc1()
                        if int(a1_desc(adapter1_ptr, ctypes.byref(desc))) < 0:
                            continue
                        # Skip Microsoft Basic Render Driver (DXGI_ADAPTER_FLAG_SOFTWARE = 2)
                        if int(desc.Flags) & 0x2:
                            continue
                        a3_ptr = ctypes.c_void_p()
                        if int(a1_qi(adapter1_ptr, ctypes.byref(iid_adapter3), ctypes.byref(a3_ptr))) < 0 or not a3_ptr.value:
                            continue
                        if int(desc.VendorId) == 0x10DE:  # NVIDIA
                            chosen_a3 = a3_ptr
                            break
                        if fallback_a3 is None:
                            fallback_a3 = a3_ptr
                        else:
                            _vtable_fn(a3_ptr, 2, ctypes.c_uint32)(a3_ptr)
                    finally:
                        a1_release(adapter1_ptr)
            finally:
                factory_release(factory_ptr)

            if chosen_a3 is None:
                chosen_a3 = fallback_a3
                fallback_a3 = None
            elif fallback_a3 is not None:
                _vtable_fn(fallback_a3, 2, ctypes.c_uint32)(fallback_a3)

            if chosen_a3 is None:
                _DXGI_FAILED = True
                return False

            _DXGI_ADAPTER3_PTR = chosen_a3
            _DXGI_RELEASE_FN = _vtable_fn(chosen_a3, 2, ctypes.c_uint32)
            _DXGI_QUERY_FN = _vtable_fn(
                chosen_a3,
                14,
                ctypes.c_long,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(_DXGIQueryVideoMemoryInfo),
            )
            _DXGI_INITIALIZED = True
            if not _ATEXIT_REGISTERED:
                atexit.register(_shutdown_all)
                _ATEXIT_REGISTERED = True
            return True
        except Exception:
            _DXGI_FAILED = True
            return False


def dxgi_query_process_vram() -> tuple[float, float, float] | None:
    """Query current process Windows WDDM VRAM via `IDXGIAdapter3::QueryVideoMemoryInfo`.

    Returns `(local_gb, budget_gb, nonlocal_gb)` in ~8 us on Windows for the NVIDIA adapter,
    or `None` on non-Windows platforms or if DXGI is unavailable.
    """
    if os.name != "nt" or not _ensure_dxgi_adapter3():
        return None
    local_info = _DXGIQueryVideoMemoryInfo()
    nonlocal_info = _DXGIQueryVideoMemoryInfo()
    with _DXGI_LOCK:
        if not _DXGI_INITIALIZED or _DXGI_ADAPTER3_PTR is None or _DXGI_QUERY_FN is None:
            return None
        try:
            # DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL = 1
            hr_loc = int(_DXGI_QUERY_FN(_DXGI_ADAPTER3_PTR, 0, 0, ctypes.byref(local_info)))
            hr_nl = int(_DXGI_QUERY_FN(_DXGI_ADAPTER3_PTR, 0, 1, ctypes.byref(nonlocal_info)))
            if hr_loc < 0 or hr_nl < 0:
                return None
            return (
                round(float(local_info.CurrentUsage) / _GIB, 4),
                round(float(local_info.Budget) / _GIB, 4),
                round(float(nonlocal_info.CurrentUsage) / _GIB, 4),
            )
        except Exception:
            return None


__all__ = [
    "dxgi_query_process_vram",
    "nvml_available",
    "nvml_gpu_metrics",
    "nvml_gpu_used",
    "nvml_gpu_util",
    "nvml_gpus",
    "nvml_smi_apps",
]
