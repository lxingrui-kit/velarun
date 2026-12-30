"""Single-controller dynamic evaluation batch-size upshift engine (`hot_ctrl`).

Safely scales up an active evaluation job's batch size in-flight when live GPU VRAM
headroom is ample, with:
  - `step >= 1` warm-up gating
  - Continuous headroom-scaled stabilization window (down to 18s fast-jump when headroom >= 45%)
  - One-sided peak-rise detection with high-headroom jitter tolerance (`max(eps, free * 0.055)`)
  - Binary bisection + quarter-step fallback inside known `[cur_bs, oom_cap)` brackets
  - 8x / 4x / 2x fast-jump + 1.5x / 1.25x fine fractional steps for `B >= 4`
  - Multi-lane concurrent upshift (`eff_free = free - unalloc_other_gb`)
  - OLS empirical VRAM slope prediction (`fit_empirical_vram_slope`)
  - Regression-only throughput saturation guard (`cur_items_s < prev * 0.95`, or custom `min_gain_ratio`)
  - Admissible-pending peer headroom reservation
  - Full reprobe unlock on peer exit, phase change, or `>= +10%` free VRAM recovery
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
import time
from typing import Any

from velarun.scheduler.gpu import EvalBatchController
from velarun.scheduler.plugin import fit_empirical_vram_slope


@dataclass
class HotEvalState:
    """Per-job live upshift tracking state."""

    stable_since_ts: float = 0.0
    window_peak_gb: float = 0.0
    peak_samples: deque[tuple[float, float]] = field(default_factory=deque)
    last_upshift_ts: float = 0.0
    upshifts: int = 0
    phase_upshifts: int = 0
    saturated: bool = False
    oom_frozen: bool = False
    last_phase: str = ""
    last_client_gen: int = 0
    last_oom_count: int = 0
    cooldown_reprobes: int = 0
    last_pause_total: int = 0
    last_pause_ts: float = 0.0
    pause_baseline_seen: bool = False
    wddm_nonlocal_base_gb: float = -1.0
    wddm_spill_frozen: bool = False
    wddm_alerted_bs: int = 0
    last_wddm_alert: str = ""
    leak_bs: int = 0
    leak_live_bs: int = 0
    leak_streak: int = 0
    leak_base_gb: float = 0.0
    leak_last_gb: float = 0.0
    leak_last_step: int = 0
    leak_warmup_until_ts: float = 0.0
    leak_warmup_armed: bool = False
    leak_alerted_bs: int = 0
    last_leak_alert: str = ""
    starved_since_ts: float = 0.0
    starved_alerted_phase: str = ""
    last_starved_alert: str = ""


def _reset_window_peak(state: HotEvalState, ts: float, used_gb: float) -> None:
    state.peak_samples.clear()
    u = float(used_gb)
    state.peak_samples.append((float(ts), u))
    state.window_peak_gb = u


def _update_sliding_window_peak(
    state: HotEvalState,
    ts: float,
    used_gb: float,
    *,
    window_s: float = 30.0,
) -> float:
    """Update 30s+ sliding-window VRAM high-water mark, keeping `state.window_peak_gb` synced."""
    t_now = float(ts)
    u = float(used_gb)
    if not state.peak_samples and state.window_peak_gb > 0.0 and state.stable_since_ts > 0.0:
        state.peak_samples.append((float(state.stable_since_ts), float(state.window_peak_gb)))
    horizon = max(float(window_s), 30.0)
    while state.peak_samples and (t_now - state.peak_samples[0][0]) > horizon:
        state.peak_samples.popleft()
    state.peak_samples.append((t_now, u))
    peak = max(v for _, v in state.peak_samples)
    state.window_peak_gb = peak
    return peak


def stabilization_window_s(
    free_gb: float,
    total_gb: float,
    *,
    min_window_s: float = 18.0,
    max_window_s: float = 45.0,
) -> float:
    """Continuous headroom-scaled stabilization window: 18s when free >= 45% of card, up to 45s when tight."""
    tot = max(1.0, float(total_gb))
    frac = max(0.0, min(1.0, float(free_gb) / tot))
    if frac >= 0.45:
        return float(min_window_s)
    if frac <= 0.12:
        return float(max_window_s)
    alpha = (0.45 - frac) / (0.45 - 0.12)
    return round(float(min_window_s) + alpha * (float(max_window_s) - float(min_window_s)), 1)


def _throughput_saturated(
    ctrl: EvalBatchController,
    *,
    regression_ratio: float = 0.95,
    min_gain_ratio: float | None = None,
    gpu_util_pct: float | None = None,
) -> bool:
    """Return True if the last upshift regressed throughput.

    Prefers token throughput (`bs_tps_samples`) when reported; otherwise falls back to
    `bs_spd_samples`, requiring `gpu_util_pct >= 85%` (when available) so heterogeneous
    prompt/generation lengths on an under-utilized GPU never falsely lock out upshifting.
    """
    bs_tps = getattr(ctrl, "bs_tps_samples", None)
    if isinstance(bs_tps, dict) and len(bs_tps) >= 2:
        ordered_tps = sorted(bs_tps.items())
        prev_bs, prev_tps = ordered_tps[-2]
        cur_bs, cur_tps = ordered_tps[-1]
        if cur_bs > prev_bs and prev_tps > 0 and cur_tps > 0:
            if min_gain_ratio is not None:
                gain = (cur_tps - prev_tps) / prev_tps
                return gain < float(min_gain_ratio)
            return cur_tps < prev_tps * float(regression_ratio)

    if len(ctrl.bs_spd_samples) < 2:
        return False
    if gpu_util_pct is not None and float(gpu_util_pct) < 85.0:
        return False
    ordered = sorted(ctrl.bs_spd_samples.items())
    prev_bs, prev_spd = ordered[-2]
    cur_bs, cur_spd = ordered[-1]
    if cur_bs <= prev_bs or prev_spd <= 0 or cur_spd <= 0:
        return False
    if min_gain_ratio is not None:
        gain = (prev_spd - cur_spd) / prev_spd
        return gain < float(min_gain_ratio)
    prev_tput = 1.0 / prev_spd
    cur_tput = 1.0 / cur_spd
    return cur_tput < prev_tput * float(regression_ratio)


def _predict_vram_gb(ctrl: EvalBatchController, cur_used_gb: float, target_bs: int) -> float:
    """Predict VRAM at `target_bs` using per-bs high-water peak OLS if >=2 batch sizes exist, else linear."""
    if hasattr(ctrl, "peak_vram_samples"):
        samples = ctrl.peak_vram_samples()
    else:
        peaks: dict[int, float] = {}
        for bs, val in getattr(ctrl, "bs_vram_samples", ()):
            b, v = int(bs), float(val)
            if v > peaks.get(b, 0.0):
                peaks[b] = v
        samples = sorted(peaks.items())
    fit = fit_empirical_vram_slope(samples)
    if fit is not None:
        intercept, slope = fit
        pred = intercept + slope * 1.10 * float(target_bs)
        return round(max(cur_used_gb, pred), 2)
    cur_bs = max(1, ctrl.cur_bs)
    # Single-point fallback when <2 distinct batch sizes exist in the current phase:
    # At tiny batch sizes (B=1..2), model weights dominate VRAM (~85-95%); a flat 0.60 static
    # fraction hallucinates massive per-item activations on large models (e.g. 9B on 22GB L4)
    # and mathematically deadlocks B=1 -> B=2 forever.
    static_frac = 0.85 if cur_bs <= 2 else (0.75 if cur_bs <= 4 else 0.60)
    base_vram = float(getattr(ctrl, "min_vram_gb", 0.0) or 0.0)
    v_static = min(cur_used_gb, max(cur_used_gb * static_frac, base_vram * 0.90))
    v_act = max(0.15, cur_used_gb - v_static)
    scale_ratio = float(target_bs) / float(cur_bs)
    return round(v_static + v_act * scale_ratio * 1.12, 2)


def _candidate_batch_sizes(
    cur_bs: int,
    *,
    max_bs: int,
    oom_cap_bs: int | None,
    allow_reprobe: bool,
    free_gb: float,
    total_gb: float,
) -> list[int]:
    """Build descending candidate batch sizes (binary bisection inside OOM bracket, else 8x/4x/2x/1.5x/1.25x)."""
    explicit_cap = int(max_bs) if int(max_bs or 0) > 0 else None
    raw_cands: list[int] = []
    if oom_cap_bs is not None and not allow_reprobe:
        ceil_bs = int(oom_cap_bs)
        if (ceil_bs - cur_bs) > max(1, cur_bs // 16):
            bisect_bs = (cur_bs + ceil_bs) // 2
            if bisect_bs > cur_bs:
                raw_cands.append(bisect_bs)
                qtr_bs = (cur_bs + bisect_bs) // 2
                if qtr_bs > cur_bs:
                    raw_cands.append(qtr_bs)
    else:
        frac_free = float(free_gb) / max(1.0, float(total_gb))
        if frac_free >= 0.75 and cur_bs <= 2:
            max_mult = 8
        elif frac_free >= 0.60 and cur_bs <= 4:
            max_mult = 4
        elif frac_free >= 0.35:
            max_mult = 2
        else:
            max_mult = 1
        for mult in (8, 4, 2):
            if mult <= max_mult:
                raw_cands.append(cur_bs * mult)
        if cur_bs >= 4:
            for num, den in ((3, 2), (5, 4)):
                step_bs = (cur_bs * num) // den
                if step_bs > cur_bs:
                    raw_cands.append(step_bs)
        elif cur_bs + 1 > cur_bs:
            raw_cands.append(cur_bs + 1)

    seen: set[int] = set()
    out: list[int] = []
    for c in raw_cands:
        c_bs = min(c, explicit_cap) if explicit_cap is not None else c
        if oom_cap_bs is not None and not allow_reprobe:
            c_bs = min(c_bs, int(oom_cap_bs) - 1)
        if c_bs <= cur_bs or c_bs in seen:
            continue
        seen.add(c_bs)
        out.append(c_bs)
    out.sort(reverse=True)
    return out


def _choose_next_bs(
    cur_bs: int,
    *,
    max_bs: int,
    oom_cap_bs: int | None,
    free_gb: float,
    total_gb: float,
    allow_reprobe: bool = False,
) -> int | None:
    cands = _candidate_batch_sizes(
        cur_bs,
        max_bs=max_bs,
        oom_cap_bs=oom_cap_bs,
        allow_reprobe=allow_reprobe,
        free_gb=free_gb,
        total_gb=total_gb,
    )
    return cands[0] if cands else None


def manage_dyn_eval_bs(
    ctrl: EvalBatchController,
    state: HotEvalState,
    *,
    card_used_gb: float,
    card_total_gb: float,
    reserve_gb: float,
    budget_gb: float | None = None,
    gpu_util_pct: float | None = None,
    is_windows: bool | None = None,
    running_on_card: int = 1,
    unalloc_other_gb: float = 0.0,
    allow_multilane: bool = False,
    pending_peer_min_vram_gb: float | None = None,
    proc_vram_gb: float | None = None,
    now: float | None = None,
    peak_rise_eps_gb: float = 0.4,
    min_window_s: float = 18.0,
    max_window_s: float = 45.0,
    min_gain_ratio: float | None = None,
    regression_ratio: float = 0.95,
    reset_bs_on_phase_change: bool | None = None,
    on_upshift: Any | None = None,
    vram_leak_min_delta_gb: float | None = None,
    vram_leak_min_steps: int = 4,
    vram_leak_warmup_s: float = 25.0,
    on_alert: Any | None = None,
) -> int | None:
    """Evaluate whether an active job should upshift (or spill-downshift) its eval batch size right now.

    Returns the newly requested `target_bs`, or `None` if no change was issued.
    """
    t = time.time() if now is None else float(now)
    eff_budget_gb = (
        max(0.0, float(budget_gb))
        if budget_gb is not None
        else max(0.0, float(card_total_gb) - float(reserve_gb))
    )
    raw_free_gb = max(0.0, eff_budget_gb - float(card_used_gb))
    ctrl.poll_ack(lanes_on_card=running_on_card, free_gb=raw_free_gb)

    cur_client_gen = int(getattr(ctrl, "client_gen", 0) or 0)
    client_changed = cur_client_gen != state.last_client_gen
    if client_changed:
        state.last_client_gen = cur_client_gen

    # Reset stale saturation/spill/pause locks on phase/client transitions (prevents bs=1 lock-in!)
    phase_changed = bool(ctrl.last_phase and state.last_phase and ctrl.last_phase != state.last_phase)
    if phase_changed or client_changed:
        state.phase_upshifts = 0
        state.saturated = False
        state.oom_frozen = False
        state.wddm_spill_frozen = False
        state.wddm_alerted_bs = 0
        state.cooldown_reprobes = 0
        state.last_pause_total = 0
        state.last_pause_ts = 0.0
        state.pause_baseline_seen = False
        state.stable_since_ts = t
        _reset_window_peak(state, t, float(card_used_gb))
        state.leak_bs = ctrl.cur_bs
        state.leak_live_bs = int(getattr(ctrl, "peak_live_bs", 0) or 0)
        state.leak_streak = 0
        state.leak_base_gb = float(card_used_gb)
        state.leak_last_gb = float(card_used_gb)
        state.leak_last_step = int(getattr(ctrl, "gpu_steps", ctrl.step_count))
        state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
        state.leak_warmup_armed = True
        state.leak_alerted_bs = 0
        state.starved_since_ts = 0.0
        state.starved_alerted_phase = ""
        if client_changed:
            state.wddm_nonlocal_base_gb = -1.0
            state.last_oom_count = ctrl.oom_count
            state.last_phase = ctrl.last_phase
            return None
        want_phase_reset = (
            bool(reset_bs_on_phase_change)
            if reset_bs_on_phase_change is not None
            else (os.environ.get("VR_RESET_BS_ON_PHASE", "").strip().lower() in ("1", "true", "yes"))
        )
        if want_phase_reset and ctrl.cur_bs > ctrl.initial_bs:
            safe_bs = max(ctrl.initial_bs, ctrl.cur_bs // 2)
            if safe_bs < ctrl.cur_bs:
                ctrl.request_bs(
                    safe_bs,
                    reason=f"phase_reset_{ctrl.last_phase}",
                    allow_reprobe=True,
                    allow_downshift=True,
                )
                state.last_phase = ctrl.last_phase
                return safe_bs
    if ctrl.last_phase:
        state.last_phase = ctrl.last_phase
    oom_just_happened = ctrl.oom_count > state.last_oom_count
    if oom_just_happened:
        state.saturated = False
        state.stable_since_ts = t
        _reset_window_peak(state, t, float(card_used_gb))
        state.last_oom_count = ctrl.oom_count
        state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
        state.leak_warmup_armed = True

    # Windows WDDM shared-RAM spill guard: detect allocator > 88% physical VRAM or DXGI non-local
    # jump > 0.25 GiB above baseline, alert, freeze upshifting, and issue immediate downshift!
    eff_is_win = (os.name == "nt") if is_windows is None else bool(is_windows)
    if eff_is_win:
        torch_res_gb = float(getattr(ctrl, "torch_reserved_gb", 0.0) or 0.0)
        dxgi_nl_gb = float(getattr(ctrl, "dxgi_nonlocal_gb", 0.0) or 0.0)
        if dxgi_nl_gb > 0.0:
            if state.wddm_nonlocal_base_gb < 0.0 or dxgi_nl_gb < state.wddm_nonlocal_base_gb:
                state.wddm_nonlocal_base_gb = dxgi_nl_gb
        nl_jump_gb = (
            max(0.0, dxgi_nl_gb - state.wddm_nonlocal_base_gb)
            if (dxgi_nl_gb > 0.0 and state.wddm_nonlocal_base_gb >= 0.0)
            else 0.0
        )
        wddm_spilled = (
            (card_total_gb > 0.0 and torch_res_gb > float(card_total_gb) * 0.88)
            or (nl_jump_gb > 0.25)
        )
        if wddm_spilled:
            state.wddm_spill_frozen = True
            if state.wddm_alerted_bs != int(ctrl.cur_bs):
                state.wddm_alerted_bs = int(ctrl.cur_bs)
                msg = (
                    f"[ALERT][WDDM_SHARED_MEM_SPILL] job={ctrl.job_name} bs={ctrl.cur_bs} "
                    f"torch_reserved={torch_res_gb:.2f}/{card_total_gb:.1f}GiB "
                    f"dxgi_nonlocal={dxgi_nl_gb:.2f}GiB (+{nl_jump_gb:.2f}GiB)! "
                    f"Freezing upshift and issuing proactive downshift to prevent PCIe shared-RAM thrash."
                )
                state.last_wddm_alert = msg
                if on_alert is not None:
                    try:
                        on_alert(ctrl.job_name, "WDDM_SHARED_MEM_SPILL", msg)
                    except Exception:
                        pass
                else:
                    try:
                        from velarun.logging import runlog as _rl

                        print(_rl.paint(msg, "orange_red"), flush=True)
                    except Exception:
                        print(msg, flush=True)
            if ctrl.cur_bs > ctrl.min_bs and ctrl.pending_target is None:
                down_bs = max(ctrl.min_bs, ctrl.cur_bs // 2)
                if down_bs < ctrl.cur_bs:
                    applied_down = ctrl.request_bs(
                        down_bs,
                        reason="wddm_spill_downshift",
                        allow_reprobe=False,
                        allow_downshift=True,
                    )
                    state.stable_since_ts = t
                    _reset_window_peak(state, t, float(card_used_gb))
                    return applied_down
            return None

    # Real-time monotonic VRAM leak detector at constant steady-state batch size:
    # Monitor PROCESS-LEVEL VRAM (`proc_vram_gb` / worker `torch_reserved_gb`) rather than whole-card
    # total VRAM so co-scheduled sibling processes launching on the same card NEVER cause false positives!
    # Fall back to `card_used_gb` ONLY when solo on card (`running_on_card <= 1`) and per-process VRAM is absent.
    worker_torch_res_gb = float(getattr(ctrl, "torch_reserved_gb", 0.0) or 0.0)
    if proc_vram_gb is not None and float(proc_vram_gb) > 0.0:
        leak_used_gb: float | None = float(proc_vram_gb)
        leak_src = "proc_vram"
    elif worker_torch_res_gb > 0.0:
        leak_used_gb = worker_torch_res_gb
        leak_src = "torch_reserved"
    elif int(running_on_card) <= 1:
        leak_used_gb = float(card_used_gb)
        leak_src = "card_solo"
    else:
        leak_used_gb = None
        leak_src = "unavailable_multilane"

    cur_live_i = int(getattr(ctrl, "peak_live_bs", 0) or 0)
    cur_gpu_steps = int(getattr(ctrl, "gpu_steps", ctrl.step_count))
    live_bs_reported = bool(getattr(ctrl, "live_bs_reported", False))
    if not state.leak_warmup_armed and cur_gpu_steps >= 1:
        state.leak_warmup_armed = True
        state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
    in_warmup = t < float(state.leak_warmup_until_ts)
    if leak_used_gb is None:
        state.leak_streak = 0
    else:
        cur_used_f = float(leak_used_gb)
        if (
            ctrl.step_count < 1
            or cur_gpu_steps < 2
            or in_warmup
            or (live_bs_reported and cur_live_i <= 0)
            or state.leak_bs <= 0
            or state.leak_base_gb < 1.0
            or ctrl.cur_bs != state.leak_bs
            or (cur_live_i > 0 and cur_live_i != state.leak_live_bs)
            or oom_just_happened
            or phase_changed
        ):
            state.leak_bs = int(ctrl.cur_bs) if (ctrl.step_count >= 1 and cur_gpu_steps >= 2 and not in_warmup) else 0
            state.leak_live_bs = cur_live_i
            state.leak_streak = 0
            state.leak_base_gb = cur_used_f
            state.leak_last_gb = cur_used_f
            state.leak_last_step = cur_gpu_steps
        elif cur_used_f > state.leak_last_gb + 0.5 and cur_gpu_steps > state.leak_last_step:
            state.leak_streak += 1
            state.leak_last_gb = cur_used_f
            state.leak_last_step = cur_gpu_steps
            if vram_leak_min_delta_gb is not None:
                leak_thresh = float(vram_leak_min_delta_gb)
            else:
                try:
                    leak_thresh = float(os.environ.get("VR_ALERT_VRAM_LEAK_GB", "8.0"))
                except ValueError:
                    leak_thresh = 8.0
            delta_gb = cur_used_f - state.leak_base_gb
            if (
                leak_thresh > 0.0
                and state.leak_streak >= max(2, int(vram_leak_min_steps))
                and delta_gb >= leak_thresh
                and state.leak_alerted_bs != int(ctrl.cur_bs)
            ):
                state.leak_alerted_bs = int(ctrl.cur_bs)
                msg = (
                    f"[ALERT][VRAM_MONOTONIC_LEAK] job={ctrl.job_name} bs={ctrl.cur_bs} "
                    f"{leak_src}={state.leak_base_gb:.1f}->{cur_used_f:.1f}GiB (+{delta_gb:.1f}GiB over "
                    f"{state.leak_streak} consecutive step-advancing rises at steady bs)! Likely tensor/cache leak "
                    f"or CUDACachingAllocator fragmentation (e.g. Dynamo recompile on variable-length forward)."
                )
                state.last_leak_alert = msg
                if on_alert is not None:
                    try:
                        on_alert(ctrl.job_name, "VRAM_MONOTONIC_LEAK", msg)
                    except Exception:
                        pass
                else:
                    try:
                        from velarun.logging import runlog as _rl

                        print(_rl.paint(msg, "orange_red"), flush=True)
                    except Exception:
                        print(msg, flush=True)
        elif cur_used_f < state.leak_last_gb - 1.0:
            state.leak_streak = 0
            state.leak_base_gb = cur_used_f
            state.leak_last_gb = cur_used_f
            state.leak_last_step = cur_gpu_steps

    # Track sliding-window VRAM high-water mark (30s+ horizon) to block empty_cache() valley mirages
    # without permanently locking out upshifts after a one-off outlier prompt completes.
    prev_window_peak = float(state.window_peak_gb)
    if state.stable_since_ts > 0.0:
        cur_window_peak = _update_sliding_window_peak(state, t, float(card_used_gb), window_s=max(30.0, float(min_window_s)))
    else:
        cur_window_peak = max(float(card_used_gb), prev_window_peak)

    # Anchor headroom to the observed sliding-window peak to block empty_cache() valley mirages.
    eff_used_for_unlock = max(float(card_used_gb), cur_window_peak)
    anchored_free_gb = max(0.0, eff_budget_gb - eff_used_for_unlock)

    # Track live pause increases once a baseline has been seen
    cur_pauses = int(getattr(ctrl, "token_budget_pauses", 0) or 0) + int(getattr(ctrl, "watermark_pauses", 0) or 0)
    if state.pause_baseline_seen and cur_pauses > state.last_pause_total:
        state.last_pause_total = cur_pauses
        state.last_pause_ts = t

    # Full reprobe unlock: peer exit, phase change, free-VRAM recovery, or sustained-headroom cooldown reprobe
    allow_reprobe = False
    cautious_reprobe = False
    if ctrl.oom_cap_bs is not None:
        if running_on_card <= 1 and ctrl.oom_was_contention:
            ctrl.clear_oom_cap()
            state.oom_frozen = False
            allow_reprobe = True
        elif running_on_card < ctrl.oom_lanes:
            state.oom_frozen = False
            allow_reprobe = True
        elif ctrl.last_phase and ctrl.oom_phase and ctrl.last_phase != ctrl.oom_phase:
            ctrl.clear_oom_cap()
            state.oom_frozen = False
            allow_reprobe = True
        elif ctrl.solo_ooms < 2 and anchored_free_gb >= (ctrl.oom_free_gb + 0.10 * eff_budget_gb):
            allow_reprobe = True
        elif (
            state.cooldown_reprobes < 3
            and anchored_free_gb >= 0.35 * eff_budget_gb
            and anchored_free_gb >= (ctrl.oom_free_gb + 0.15 * eff_budget_gb)
            and (t - max(float(ctrl.last_change_ts), float(state.last_upshift_ts))) >= 60.0
        ):
            # Escapes outlier-OOM lock-in at tiny B (e.g. bs=1 with >35% VRAM free for >=60s) via gentle climb!
            state.oom_frozen = False
            allow_reprobe = True
            cautious_reprobe = True

    # Never upshift before genuine GPU execution has actually occurred in this phase
    # (prevents disk-resume heartbeats or cold JIT compile with live_bs=0 from triggering blind 2x jumps!).
    if ctrl.pending_target is not None or ctrl.step_count < 1 or cur_gpu_steps < 1:
        return None
    if live_bs_reported and cur_live_i <= 0:
        return None

    if state.wddm_spill_frozen:
        return None

    # Admission-starvation detector: expose silent B=1 degradation while target BS >= 4 and work remains.
    live_bs_now = int(getattr(ctrl, "last_live_bs", 0) or 0)
    rem_items_now = int(getattr(ctrl, "last_total_items", 0) or 0)
    wm_pauses_now = int(getattr(ctrl, "watermark_pauses", 0) or 0)
    is_starved_now = (
        live_bs_now == 1
        and int(ctrl.cur_bs) >= 4
        and rem_items_now >= 4
        and wm_pauses_now > 0
    )
    if is_starved_now:
        if state.starved_since_ts <= 0.0:
            state.starved_since_ts = t
        elif (t - state.starved_since_ts) >= 45.0:
            ph_key = str(ctrl.last_phase or "_")
            if state.starved_alerted_phase != ph_key:
                state.starved_alerted_phase = ph_key
                msg = (
                    f"[ALERT][ADMISSION_STARVED] job={ctrl.job_name} phase={ctrl.last_phase or '?'} "
                    f"live_bs=1/{ctrl.cur_bs} (remaining={rem_items_now}, watermark_pauses={wm_pauses_now}) "
                    "for >=45s! Engine admission is throttled to B=1."
                )
                state.last_starved_alert = msg
                if on_alert is not None:
                    try:
                        on_alert(msg)
                    except Exception:
                        pass
                else:
                    try:
                        from velarun.logging import runlog as _rl

                        print(_rl.paint(msg, "orange_red"), flush=True)
                    except Exception:
                        print(msg, flush=True)
    else:
        state.starved_since_ts = 0.0

    # Single-Authority Fixed-Pool Yield: when the inference engine owns a vLLM-style fixed VRAM pool
    # (`fixed_pool=True`), VelaRun NEVER interferes with batch size (pure telemetry/alerting only).
    if bool(getattr(ctrl, "fixed_pool", False)):
        return None

    if running_on_card > 1 and not allow_multilane:
        return None

    if state.saturated:
        return None
    if _throughput_saturated(
        ctrl,
        regression_ratio=regression_ratio,
        min_gain_ratio=min_gain_ratio,
        gpu_util_pct=gpu_util_pct,
    ):
        state.saturated = True
        return None

    free_gb = max(0.0, raw_free_gb - max(0.0, float(unalloc_other_gb)))
    if pending_peer_min_vram_gb is not None and pending_peer_min_vram_gb > 0:
        if free_gb >= float(pending_peer_min_vram_gb):
            free_gb = max(0.0, free_gb - float(pending_peer_min_vram_gb))
    if free_gb <= 1.0:
        return None

    # One-sided peak-rise stabilization with high-headroom jitter tolerance
    if state.stable_since_ts <= 0.0:
        state.stable_since_ts = t
        _reset_window_peak(state, t, float(card_used_gb))
        return None

    # Guard against transient empty_cache() valleys at phase/wave boundaries:
    # anchor headroom & VRAM projection to the sliding-window peak, never a momentary dip.
    eff_used_gb = max(float(card_used_gb), cur_window_peak)
    peak_free_gb = max(0.0, eff_budget_gb - eff_used_gb - max(0.0, float(unalloc_other_gb)))
    free_gb = min(free_gb, peak_free_gb)
    if free_gb <= 1.0:
        return None

    # Same-phase OOM thrashing circuit-breaker: after repeated solo OOMs in the same phase
    # while VRAM is already near capacity (>=78%), stop bisecting upward to avoid OOM sawtooth.
    phase_ooms = int(getattr(ctrl, "phase_solo_ooms", ctrl.solo_ooms))
    if not allow_reprobe and ctrl.oom_cap_bs is not None:
        if state.oom_frozen:
            return None
        if eff_budget_gb > 0.0:
            used_frac = eff_used_gb / eff_budget_gb
            if (phase_ooms >= 2 and used_frac >= 0.78) or (phase_ooms >= 1 and used_frac >= 0.88):
                state.oom_frozen = True
                return None

    eff_tol_gb = max(float(peak_rise_eps_gb), free_gb * 0.055)
    if float(card_used_gb) > prev_window_peak + eff_tol_gb:
        state.stable_since_ts = t
        return None

    free_frac = free_gb / max(1.0, float(card_total_gb))
    eff_min_window_s = float(min_window_s)
    if (
        (state.upshifts == 0 or state.phase_upshifts == 0)
        and phase_ooms == 0
        and free_frac >= 0.45
        and abs(float(min_window_s) - 18.0) < 1e-6
    ):
        # Fast-start upshift window on ample headroom (applies on first ramp-up of EVERY phase,
        # not just phase 0, so short multi-arm phases on 40-96 GiB cards actually ramp up!).
        eff_min_window_s = 6.0 if free_frac >= 0.60 else 8.0
    win_s = stabilization_window_s(
        free_gb,
        card_total_gb,
        min_window_s=eff_min_window_s,
        max_window_s=max_window_s,
    )
    if (t - state.stable_since_ts) < win_s:
        return None

    # Anti-runaway delta-window pause gate & demand-saturation gate:
    # Block upshift while token-budget/watermark pauses are actively increasing (within last max(win_s, 30s)),
    # then self-heal automatically once 30s pass with zero new pauses.
    pause_gate_window_s = max(float(win_s), 30.0)
    if cur_pauses > 0:
        if not state.pause_baseline_seen:
            state.pause_baseline_seen = True
            state.last_pause_total = cur_pauses
            state.last_pause_ts = t
            return None
        if cur_pauses > state.last_pause_total:
            state.last_pause_total = cur_pauses
            state.last_pause_ts = t
            return None
        if (t - state.last_pause_ts) < pause_gate_window_s:
            return None

    peak_live = int(getattr(ctrl, "peak_live_bs", 0) or 0)
    total_demand = int(getattr(ctrl, "last_total_items", 0) or 0)
    if total_demand > 0 and ctrl.cur_bs >= total_demand:
        return None
    if peak_live > 0 and peak_live < max(1, int(ctrl.cur_bs * 0.70)):
        return None

    eff_max_bs = ctrl.max_bs
    if total_demand > 0:
        eff_max_bs = min(eff_max_bs, total_demand) if eff_max_bs > 0 else total_demand

    cands = _candidate_batch_sizes(
        ctrl.cur_bs,
        max_bs=eff_max_bs,
        oom_cap_bs=ctrl.oom_cap_bs,
        allow_reprobe=allow_reprobe,
        free_gb=free_gb,
        total_gb=card_total_gb,
    )
    if cautious_reprobe and cands:
        # Cap cooldown reprobe conservatively: bisect untried [cur_bs, oom_cap_bs) first and
        # never jump strictly above known oom_cap_bs on a cooldown reprobe!
        gentle_cap = max(ctrl.cur_bs + 1, ctrl.cur_bs * 2)
        if ctrl.oom_cap_bs is not None:
            gap = int(ctrl.oom_cap_bs) - int(ctrl.cur_bs)
            if gap > max(1, int(ctrl.cur_bs) // 8):
                bisect_mid = (int(ctrl.cur_bs) + int(ctrl.oom_cap_bs)) // 2
                gentle_cap = min(gentle_cap, max(ctrl.cur_bs + 1, bisect_mid))
            else:
                gentle_cap = min(gentle_cap, int(ctrl.oom_cap_bs))
        cands = [c for c in cands if c <= gentle_cap] or ([gentle_cap] if gentle_cap > ctrl.cur_bs else [])
    if not cands:
        return None

    effective_budget = eff_used_gb + free_gb
    chosen: tuple[int, float] | None = None
    for cand in cands:
        pred = _predict_vram_gb(ctrl, eff_used_gb, cand)
        if pred <= effective_budget:
            chosen = (cand, pred)
            break
    if chosen is None:
        return None

    cand_bs, pred_gb = chosen
    applied = ctrl.request_bs(
        cand_bs,
        reason=f"hot_upshift_pred_{pred_gb:.1f}G",
        allow_reprobe=allow_reprobe,
    )
    if applied <= ctrl.cur_bs:
        return None
    state.upshifts += 1
    state.phase_upshifts += 1
    if cautious_reprobe:
        state.cooldown_reprobes += 1
    state.last_upshift_ts = t
    state.stable_since_ts = t
    _reset_window_peak(state, t, float(card_used_gb))
    state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
    state.leak_warmup_armed = True
    if on_upshift is not None:
        try:
            on_upshift(ctrl.job_name, ctrl.cur_bs, applied, pred_gb)
        except Exception:
            pass
    return applied
