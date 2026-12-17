#!/usr/bin/env python3
"""GPU / CPU / Host-RAM hardware probe, single-core CPU check, and concurrency estimation."""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time

DEFAULT_SCALE_VRAM: dict[str, dict[str, float]] = {
    "1B": {"default": 12.0, "eval": 8.0},
    "3B": {"default": 18.0, "eval": 12.0},
    "4B": {"default": 20.0, "eval": 14.0},
    "7B": {"default": 24.0, "eval": 16.0},
    "8B": {"default": 30.0, "eval": 20.0},
    "14B": {"default": 36.0, "eval": 24.0},
}

_SLOW_CPU_MS_WARN = 55.0
_LEGACY_CPU_PAT = re.compile(r"xeon.*e5[- ]|opteron|atom\b|celeron\b", re.IGNORECASE)


def env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def env_i(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


def _load_scale_vram(scale_vram: dict[str, dict[str, float]] | None = None) -> dict[str, dict[str, float]]:
    if scale_vram:
        return scale_vram
    raw = os.environ.get("VR_SCALE_VRAM_JSON", "").strip()
    if raw:
        try:
            doc = json.loads(raw)
            if isinstance(doc, dict):
                return {str(k): dict(v) for k, v in doc.items() if isinstance(v, dict)}
        except ValueError:
            pass
    return DEFAULT_SCALE_VRAM


def model_scale(model_repo: str | None = None) -> str:
    """Extract scale tag (e.g. '3B', '8B', '14B') from model repo or env."""
    repo = model_repo or os.environ.get("VR_MODEL_REPO") or ""
    m = re.search(r"(\d+(?:\.\d+)?)B", repo or "")
    return f"{m.group(1)}B" if m else "unknown"


def default_vram(
    kind: str = "default",
    model_repo: str | None = None,
    scale_vram: dict[str, dict[str, float]] | None = None,
) -> float:
    """Estimate single-worker VRAM (GiB) when no measured profile exists."""
    env = os.environ.get("VR_WORKER_VRAM_GB")
    if env:
        try:
            return float(env)
        except ValueError:
            pass
    table = _load_scale_vram(scale_vram)
    tbl = table.get(model_scale(model_repo)) or table.get("3B") or {"default": 18.0}
    if kind in tbl:
        return float(tbl[kind])
    if "default" in tbl:
        return float(tbl["default"])
    if tbl:
        return float(next(iter(tbl.values())))
    return 18.0


def _visible_indices() -> list[int] | None:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not cvd:
        return None
    try:
        return [int(x) for x in cvd.split(",") if x.strip() != ""]
    except ValueError:
        return None


def gpu_info() -> tuple[str | None, int, str]:
    """Return (names, min_vram_mib, source). Prefers nvidia-smi, falls back to torch."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
        rows = [r.split(",") for r in out.splitlines() if r.strip()]
        parsed = [(r[0].strip(), int(float(r[1].strip()))) for r in rows if len(r) >= 2]
        if parsed:
            vis = _visible_indices()
            picked = [parsed[i] for i in vis if 0 <= i < len(parsed)] if vis else parsed
            if not picked:
                picked = parsed[:1]
            names = " | ".join(n for n, _ in picked)
            vram = min(m for _, m in picked)
            return names, vram, "nvidia-smi"
    except Exception:
        pass
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return p.name, round(p.total_memory / 2**20), "torch"
    except Exception:
        pass
    return None, 0, "none"


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def ram_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024**2, 1)
    except OSError:
        pass
    return None


def cpu_single_core_info() -> tuple[str, float | None]:
    """Return `(cpu_model_name, max_mhz_or_none)` preferring sysfs `cpufreq/*_max_freq` over idle `/proc/cpuinfo`."""
    model = ""
    mhz_vals: list[float] = []
    for sysfs_p in (
        "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq",
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq",
    ):
        try:
            with open(sysfs_p, encoding="utf-8") as fh:
                khz = float(fh.read().strip())
            if khz > 0:
                mhz_vals.append(khz / 1000.0)
                break
        except (OSError, ValueError):
            continue
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                low = line.lower()
                if not model and (low.startswith("model name") or low.startswith("hardware")):
                    _, _, rhs = line.partition(":")
                    model = " ".join(rhs.strip().split())
                elif not mhz_vals and low.startswith("cpu mhz"):
                    _, _, rhs = line.partition(":")
                    try:
                        mhz_vals.append(float(rhs.strip()))
                    except ValueError:
                        pass
    except OSError:
        pass
    if not model:
        model = platform.processor() or platform.machine() or "unknown"
    mhz = round(max(mhz_vals), 1) if mhz_vals else None
    return model, mhz


def cpu_single_core_bench(iterations: int = 300_000) -> float:
    """Run a ~15-60ms pure-Python single-core micro-benchmark; returns elapsed ms.

    Flags slow legacy CPUs (e.g. Broadwell Xeon E5, throttled E-cores) that bottleneck
    Python tokenizers, DataLoader collation, and GPU kernel launch dispatch.
    """
    n = max(10_000, int(iterations))
    t0 = time.perf_counter()
    acc = 0
    for i in range(n):
        acc = (acc * 31 + i) & 0xFFFFFFFF
    _ = acc
    return round((time.perf_counter() - t0) * 1000.0, 2)


def probe(
    *,
    run_cpu_bench: bool = True,
    worker_vram_gb: float | None = None,
    scale_vram: dict[str, dict[str, float]] | None = None,
) -> dict:
    """Probe hardware + single-core CPU responsiveness + coarse concurrency estimate."""
    info = plan(worker_vram_gb=worker_vram_gb, scale_vram=scale_vram)
    cpu_model, cpu_mhz = cpu_single_core_info()
    sc_ms = cpu_single_core_bench() if run_cpu_bench else None
    weak_cpu = bool(
        (sc_ms is not None and sc_ms >= _SLOW_CPU_MS_WARN)
        or _LEGACY_CPU_PAT.search(cpu_model or "")
    )
    info["cpu_model"] = cpu_model
    info["cpu_mhz"] = cpu_mhz
    info["cpu_ghz"] = round(cpu_mhz / 1000.0, 2) if cpu_mhz else None
    info["cpu_sc_ms"] = sc_ms
    info["cpu_single_score"] = round(1000.0 / max(sc_ms, 0.1), 1) if sc_ms is not None else None
    info["weak_cpu"] = weak_cpu
    if weak_cpu:
        msg = (
            f"Weak single-core host CPU detected ({cpu_model}, bench={sc_ms}ms >= {_SLOW_CPU_MS_WARN:.0f}ms): "
            "Python dispatch/tokenization may bottleneck GPU utilization"
        )
        info["warnings"].append(msg)
    return info


def plan(
    worker_vram_gb: float | None = None,
    scale_vram: dict[str, dict[str, float]] | None = None,
) -> dict:
    """Compute coarse hardware summary & legacy slot estimate."""
    names, vram_mib, src = gpu_info()
    vram_env = os.environ.get("VR_VRAM_GB")
    if vram_env:
        vram, src = float(vram_env), "env"
    else:
        vram = vram_mib / 1024.0
    cpu = cpu_count()
    ram = ram_gb()
    per_vram = (
        float(worker_vram_gb)
        if worker_vram_gb is not None
        else default_vram("default", scale_vram=scale_vram)
    )
    per_cpu = max(1, int(os.environ.get("VR_CPU_PER_WORKER") or 2))
    per_ram = env_f("VR_RAM_PER_WORKER_GB", 4.0)
    max_slots = max(1, int(os.environ.get("VR_MAX_SLOTS") or 12))

    s_vram = max(1, int(vram * 0.92 // max(per_vram, 0.1))) if vram else 1
    s_cpu = max(1, cpu // per_cpu)
    s_ram = max(1, int(ram // max(per_ram, 0.1))) if ram else 99
    slots = max(1, min(s_vram, s_cpu, s_ram, max_slots))
    tier = (
        "S" if slots <= 1 else
        "M" if slots <= 2 else
        "L" if slots <= 4 else
        "XL" if slots <= 8 else
        "XXL"
    )

    warnings: list[str] = []
    if src == "none":
        warnings.append("No GPU detected: falling back to CPU execution")
    elif vram < 10:
        warnings.append(f"Low VRAM ({vram:.1f} GiB): heavy tasks may not co-run; >=24 GiB recommended")
    return {
        "gpu_name": names or "CPU",
        "vram_mib": vram_mib,
        "vram_gb": round(vram, 2),
        "vram_source": src,
        "cpu": cpu,
        "ram_gb": ram,
        "worker_vram_gb": per_vram,
        "cpu_per_worker": per_cpu,
        "ram_per_worker_gb": per_ram,
        "slots": slots,
        "tier": tier,
        "breakdown": {"vram": s_vram, "cpu": s_cpu, "ram": s_ram, "cap": max_slots},
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--help" in args or "-h" in args:
        print("Usage: vr-gpu-profile [--json] [--no-cpu-bench]")
        return 0
    p = probe(run_cpu_bench="--no-cpu-bench" not in args)
    if "--json" in args:
        print(json.dumps(p, ensure_ascii=False))
        return 0
    vram_s = f"{p['vram_gb']:.1f}G" if isinstance(p.get("vram_gb"), (int, float)) else "n/a"
    ram_s = f"{p['ram_gb']:.1f}G" if isinstance(p.get("ram_gb"), (int, float)) else "n/a"
    sc_s = f" ({p['cpu_sc_ms']}ms)" if p.get("cpu_sc_ms") is not None else ""
    print(
        f"[hw] {p['gpu_name']} ({vram_s}) | "
        f"{p['cpu']}C {p.get('cpu_model', 'unknown')}{sc_s} | "
        f"{ram_s} RAM | slots={p['slots']}"
    )
    for w in p["warnings"]:
        print(f"[WARN] {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
