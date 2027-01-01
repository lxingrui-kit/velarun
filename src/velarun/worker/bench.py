"""Thermal-drift-resistant Interleaved A/B CUDA/CPU Micro-Benchmarking (`interleaved_cuda_bench`).

Sequential A-then-B benchmarks on laptop GPUs (e.g., RTX 5070) or shared cloud GPUs suffer from
boost-clock ramp and thermal throttling, systematically biasing whichever arm runs first or last.
`interleaved_cuda_bench` runs every arm in interleaved rounds (optionally shuffled per round)
using CUDA Events (or `perf_counter` on CPU) and reports median, IQR, p95, relative speedup vs.
a reference arm, plus explicit first-half vs. second-half thermal drift diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import statistics
import time
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class ArmBenchSummary:
    """Exact summary statistics for one benchmark arm across interleaved rounds."""

    name: str
    iters: int
    median_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    p25_ms: float
    p75_ms: float
    iqr_ms: float
    p95_ms: float
    speedup_vs_ref: float
    first_half_median_ms: float
    second_half_median_ms: float
    drift_pct: float
    samples_ms: tuple[float, ...]

    def to_dict(self, *, include_samples: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "iters": self.iters,
            "median_ms": round(self.median_ms, 4),
            "mean_ms": round(self.mean_ms, 4),
            "min_ms": round(self.min_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "p25_ms": round(self.p25_ms, 4),
            "p75_ms": round(self.p75_ms, 4),
            "iqr_ms": round(self.iqr_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "speedup_vs_ref": round(self.speedup_vs_ref, 4),
            "first_half_median_ms": round(self.first_half_median_ms, 4),
            "second_half_median_ms": round(self.second_half_median_ms, 4),
            "drift_pct": round(self.drift_pct, 2),
        }
        if include_samples:
            out["samples_ms"] = [round(x, 4) for x in self.samples_ms]
        return out


@dataclass(frozen=True)
class InterleavedBenchReport:
    """Aggregate report from `interleaved_cuda_bench`."""

    arms: dict[str, ArmBenchSummary]
    ref_arm: str
    warmup: int
    iters: int
    shuffled: bool
    device: str
    drift_warning: bool

    def to_dict(self, *, include_samples: bool = False) -> dict[str, Any]:
        return {
            "ref_arm": self.ref_arm,
            "warmup": self.warmup,
            "iters": self.iters,
            "shuffled": self.shuffled,
            "device": self.device,
            "drift_warning": self.drift_warning,
            "arms": {k: v.to_dict(include_samples=include_samples) for k, v in self.arms.items()},
        }

    def format_table(self) -> str:
        header = (
            f"Interleaved Bench (device={self.device}, warmup={self.warmup}, iters={self.iters}, "
            f"ref={self.ref_arm}, drift_warn={self.drift_warning})"
        )
        cols = f"{'Arm':<24} {'Median(ms)':>10} {'IQR(ms)':>9} {'p95(ms)':>9} {'Speedup':>9} {'Drift%':>8}"
        sep = "-" * len(cols)
        lines = [header, cols, sep]
        for name, st in self.arms.items():
            lines.append(
                f"{name:<24} {st.median_ms:>10.3f} {st.iqr_ms:>9.3f} {st.p95_ms:>9.3f} "
                f"{st.speedup_vs_ref:>8.2f}x {st.drift_pct:>+7.1f}%"
            )
        return "\n".join(lines)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * float(len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def interleaved_cuda_bench(
    arms: Mapping[str, Callable[[], Any]],
    *,
    warmup: int = 5,
    iters: int = 30,
    ref_arm: str | None = None,
    shuffle_rounds: bool = True,
    seed: int = 0,
    drift_warn_pct: float = 8.0,
    device: Any | None = None,
    use_cuda_events: bool | None = None,
) -> InterleavedBenchReport:
    """Run thermal-drift-resistant interleaved A/B timing across named callables `arms`.

    Args:
        arms: Ordered mapping `{arm_name: zero_arg_callable}` (at least 1 arm).
        warmup: Interleaved warmup rounds executed before measurement.
        iters: Measured interleaved rounds (each arm runs once per round).
        ref_arm: Reference arm name for `speedup_vs_ref` (defaults to first key in `arms`).
        shuffle_rounds: Randomize arm execution order within every round (cancels thermal/order bias).
        seed: Deterministic RNG seed for round shuffling.
        drift_warn_pct: Flag `drift_warning=True` if any arm's 2nd-half vs 1st-half median drifts
            by more than `drift_warn_pct` percent.
        device: Optional CUDA device (`"cuda:0"`, `torch.device(...)`, or `"cpu"`).
        use_cuda_events: Override CUDA Event timing (`None` auto-detects when CUDA is active/available).
    """
    if not arms:
        raise ValueError("interleaved_cuda_bench requires at least one arm")
    arm_names = list(arms.keys())
    eff_ref = ref_arm if (ref_arm is not None and ref_arm in arms) else arm_names[0]
    eff_warmup = max(0, int(warmup))
    eff_iters = max(1, int(iters))

    torch_mod: Any = None
    cuda_mode = False
    dev_label = "cpu"
    want_cuda = (
        bool(use_cuda_events)
        if use_cuda_events is not None
        else (device is None or str(device).lower().startswith("cuda"))
    )
    if want_cuda:
        try:
            import torch as _t  # type: ignore[import-not-found]

            if _t.cuda.is_available():
                torch_mod = _t
                cuda_mode = True
                tdev = _t.device(device) if device is not None else _t.device("cuda", _t.cuda.current_device())
                dev_label = f"cuda:{tdev.index if tdev.index is not None else 0}"
        except Exception:
            cuda_mode = False
    elif device is not None:
        dev_label = str(device)

    rng = random.Random(int(seed))

    # Interleaved warmup rounds (stabilizes Triton JIT, cuBLAS workspace, and boost clocks)
    for _ in range(eff_warmup):
        order = list(arm_names)
        if shuffle_rounds and len(order) > 1:
            rng.shuffle(order)
        for name in order:
            arms[name]()
        if cuda_mode:
            torch_mod.cuda.synchronize()

    samples: dict[str, list[float]] = {name: [] for name in arm_names}

    for _ in range(eff_iters):
        order = list(arm_names)
        if shuffle_rounds and len(order) > 1:
            rng.shuffle(order)
        for name in order:
            fn = arms[name]
            if cuda_mode:
                torch_mod.cuda.synchronize()
                ev0 = torch_mod.cuda.Event(enable_timing=True)
                ev1 = torch_mod.cuda.Event(enable_timing=True)
                ev0.record()
                fn()
                ev1.record()
                torch_mod.cuda.synchronize()
                dt_ms = float(ev0.elapsed_time(ev1))
            else:
                t0 = time.perf_counter()
                fn()
                dt_ms = (time.perf_counter() - t0) * 1000.0
            samples[name].append(dt_ms)

    medians = {name: float(statistics.median(vals)) for name, vals in samples.items()}
    ref_med = max(1e-9, medians[eff_ref])

    summaries: dict[str, ArmBenchSummary] = {}
    any_drift = False
    for name in arm_names:
        vals = samples[name]
        svals = sorted(vals)
        med = medians[name]
        p25 = _percentile(svals, 0.25)
        p75 = _percentile(svals, 0.75)
        p95 = _percentile(svals, 0.95)
        half = max(1, len(vals) // 2)
        h1 = float(statistics.median(vals[:half]))
        h2 = float(statistics.median(vals[half:])) if len(vals) > 1 else h1
        drift_pct = ((h2 - h1) / max(1e-9, h1)) * 100.0
        if len(vals) >= 4 and abs(drift_pct) >= float(drift_warn_pct):
            any_drift = True
        summaries[name] = ArmBenchSummary(
            name=name,
            iters=len(vals),
            median_ms=med,
            mean_ms=float(statistics.fmean(vals)),
            min_ms=float(svals[0]),
            max_ms=float(svals[-1]),
            p25_ms=p25,
            p75_ms=p75,
            iqr_ms=max(0.0, p75 - p25),
            p95_ms=p95,
            speedup_vs_ref=(ref_med / max(1e-9, med)),
            first_half_median_ms=h1,
            second_half_median_ms=h2,
            drift_pct=drift_pct,
            samples_ms=tuple(vals),
        )

    return InterleavedBenchReport(
        arms=summaries,
        ref_arm=eff_ref,
        warmup=eff_warmup,
        iters=eff_iters,
        shuffled=bool(shuffle_rounds),
        device=dev_label,
        drift_warning=any_drift,
    )


__all__ = [
    "ArmBenchSummary",
    "InterleavedBenchReport",
    "interleaved_cuda_bench",
]
