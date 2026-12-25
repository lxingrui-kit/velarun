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

from dataclasses import dataclass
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
    last_upshift_ts: float = 0.0
    upshifts: int = 0
    saturated: bool = False
    oom_frozen: bool = False
    last_phase: str = ""
    last_client_gen: int = 0
    last_oom_count: int = 0
    cooldown_reprobes: int = 0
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
) -> bool:
    """Return True if the last upshift regressed item throughput (or missed optional `min_gain_ratio`)."""
    if len(ctrl.bs_spd_samples) < 2:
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
    running_on_card: int = 1,
    unalloc_other_gb: float = 0.0,
    allow_multilane: bool = False,
    pending_peer_min_vram_gb: float | None = None,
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
    """Evaluate whether an active job should upshift its eval batch size right now.

    Returns the newly requested `target_bs`, or `None` if no change was issued.
    """
    t = time.time() if now is None else float(now)
    budget_gb = max(0.0, float(card_total_gb) - float(reserve_gb))
    raw_free_gb = max(0.0, budget_gb - float(card_used_gb))
    ctrl.poll_ack(lanes_on_card=running_on_card, free_gb=raw_free_gb)

    cur_client_gen = int(getattr(ctrl, "client_gen", 0) or 0)
    client_changed = cur_client_gen != state.last_client_gen
    if client_changed:
        state.last_client_gen = cur_client_gen

    # Reset stale saturation locks on phase/client transitions or after OOM stepdowns (prevents bs=1 lock-in!)
    phase_changed = bool(ctrl.last_phase and state.last_phase and ctrl.last_phase != state.last_phase)
    if phase_changed or client_changed:
        state.saturated = False
        state.oom_frozen = False
        state.cooldown_reprobes = 0
        state.stable_since_ts = t
        state.window_peak_gb = float(card_used_gb)
        state.leak_bs = ctrl.cur_bs
        state.leak_live_bs = int(getattr(ctrl, "peak_live_bs", 0) or 0)
        state.leak_streak = 0
        state.leak_base_gb = float(card_used_gb)
        state.leak_last_gb = float(card_used_gb)
        state.leak_last_step = int(getattr(ctrl, "gpu_steps", ctrl.step_count))
        state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
        state.leak_warmup_armed = True
        state.leak_alerted_bs = 0
        if client_changed:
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
                ctrl.request_bs(safe_bs, reason=f"phase_reset_{ctrl.last_phase}", allow_reprobe=True)
                state.last_phase = ctrl.last_phase
                return safe_bs
    if ctrl.last_phase:
        state.last_phase = ctrl.last_phase
    oom_just_happened = ctrl.oom_count > state.last_oom_count
    if oom_just_happened:
        state.saturated = False
        state.stable_since_ts = t
        state.window_peak_gb = float(card_used_gb)
        state.last_oom_count = ctrl.oom_count
        state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
        state.leak_warmup_armed = True

    # Real-time monotonic VRAM leak detector at constant steady-state batch size:
    # Eliminates false positives during cold prefill, CUDA Graph capture, upshift ramp-up, and OOM recovery
    # by requiring: (a) genuine GPU steps >= 2, (b) live active batch slots > 0 (when reported) and stable,
    # (c) past post-transition warmup grace period, AND (d) VRAM rises across distinct advancing GPU steps.
    cur_used_f = float(card_used_gb)
    cur_live_i = int(getattr(ctrl, "peak_live_bs", 0) or 0)
    cur_gpu_steps = int(getattr(ctrl, "gpu_steps", ctrl.step_count))
    live_bs_reported = bool(getattr(ctrl, "live_bs_reported", False))
    if not state.leak_warmup_armed and cur_gpu_steps >= 1:
        state.leak_warmup_armed = True
        state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
    in_warmup = t < float(state.leak_warmup_until_ts)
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
                f"vram={state.leak_base_gb:.1f}->{cur_used_f:.1f}GiB (+{delta_gb:.1f}GiB over "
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

    # Anchor headroom to the observed window peak to block empty_cache() valley mirages.
    eff_used_for_unlock = max(float(card_used_gb), float(state.window_peak_gb))
    anchored_free_gb = max(0.0, budget_gb - eff_used_for_unlock)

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
        elif ctrl.solo_ooms < 2 and anchored_free_gb >= (ctrl.oom_free_gb + 0.10 * budget_gb):
            allow_reprobe = True
        elif (
            state.cooldown_reprobes < 3
            and anchored_free_gb >= 0.35 * budget_gb
            and anchored_free_gb >= (ctrl.oom_free_gb + 0.15 * budget_gb)
            and (t - max(float(ctrl.last_change_ts), float(state.last_upshift_ts))) >= 60.0
        ):
            # Escapes outlier-OOM lock-in at tiny B (e.g. bs=1 with >35% VRAM free for >=60s) via gentle 2x climb!
            state.oom_frozen = False
            allow_reprobe = True
            cautious_reprobe = True

    # Never upshift before genuine GPU execution has actually occurred in this phase
    # (prevents disk-resume heartbeats or cold JIT compile with live_bs=0 from triggering blind 2x jumps!).
    if ctrl.pending_target is not None or ctrl.step_count < 1 or cur_gpu_steps < 1:
        return None
    if live_bs_reported and cur_live_i <= 0:
        return None

    if running_on_card > 1 and not allow_multilane:
        return None

    if state.saturated:
        return None
    if _throughput_saturated(ctrl, regression_ratio=regression_ratio, min_gain_ratio=min_gain_ratio):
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
        state.window_peak_gb = float(card_used_gb)
        return None

    # Guard against transient empty_cache() valleys at phase/wave boundaries:
    # anchor headroom & VRAM projection to the observed window peak, never a momentary dip.
    eff_used_gb = max(float(card_used_gb), float(state.window_peak_gb))
    peak_free_gb = max(0.0, budget_gb - eff_used_gb - max(0.0, float(unalloc_other_gb)))
    free_gb = min(free_gb, peak_free_gb)
    if free_gb <= 1.0:
        return None

    # Same-phase OOM thrashing circuit-breaker: after repeated solo OOMs in the same phase
    # while VRAM is already near capacity (>=78%), stop bisecting upward to avoid OOM sawtooth.
    phase_ooms = int(getattr(ctrl, "phase_solo_ooms", ctrl.solo_ooms))
    if not allow_reprobe and ctrl.oom_cap_bs is not None:
        if state.oom_frozen:
            return None
        if budget_gb > 0.0:
            used_frac = eff_used_gb / budget_gb
            if (phase_ooms >= 2 and used_frac >= 0.78) or (phase_ooms >= 1 and used_frac >= 0.88):
                state.oom_frozen = True
                return None

    eff_tol_gb = max(float(peak_rise_eps_gb), free_gb * 0.055)
    if float(card_used_gb) > state.window_peak_gb + eff_tol_gb:
        state.window_peak_gb = float(card_used_gb)
        state.stable_since_ts = t
        return None

    win_s = stabilization_window_s(
        free_gb,
        card_total_gb,
        min_window_s=min_window_s,
        max_window_s=max_window_s,
    )
    if (t - state.stable_since_ts) < win_s:
        return None

    # Anti-runaway demand-saturation & token-budget/watermark gate: NEVER upshift cur_bs if the
    # worker is already paused by Celeris token-budget/VRAM-watermark admission, has not filled
    # >=70% of cur_bs, or already covers every item in the current phase!
    if int(getattr(ctrl, "token_budget_pauses", 0) or 0) > 0 or int(getattr(ctrl, "watermark_pauses", 0) or 0) > 0:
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
        # Cap cooldown reprobe jumps conservatively to <= 2x cur_bs so recovery climbs smoothly without re-OOMing
        gentle_cap = max(ctrl.cur_bs + 1, ctrl.cur_bs * 2)
        cands = [c for c in cands if c <= gentle_cap] or [gentle_cap]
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
    if cautious_reprobe:
        state.cooldown_reprobes += 1
    state.last_upshift_ts = t
    state.stable_since_ts = t
    state.window_peak_gb = float(card_used_gb)
    state.leak_warmup_until_ts = t + max(0.0, float(vram_leak_warmup_s))
    state.leak_warmup_armed = True
    if on_upshift is not None:
        try:
            on_upshift(ctrl.job_name, ctrl.cur_bs, applied, pred_gb)
        except Exception:
            pass
    return applied
