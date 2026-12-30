"""Job admission helpers, exclusive GPU lock/preemption coordination, and per-process VRAM budget splitting."""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable

from velarun.host import gpu_lock as gpu_lock_mod
from velarun.logging import runlog
from velarun.scheduler import perf
from velarun.scheduler.manifest import Job, Variant
from velarun.sys import hw as hw_mod


def effective_variant_vram(
    job: Job,
    var: Variant,
    all_v: list[Variant],
    *,
    prof: dict[str, float],
    pprof: dict[str, Any],
    gpu_name: str,
    plugin: Any,
    scale: str | None,
    min_job_gb: float,
    peak_margin: float,
    min_vram_floor: dict[str, float],
) -> float:
    """Resolve effective VRAM reservation (GiB) for `var` using profile -> interpolation -> floor."""
    if job.cpu:
        return 0.0
    if var.profile_key in prof:
        base = float(prof[var.profile_key])
    else:
        anchor = next((o for o in all_v if o.profile_key in prof and o.micro_bs > 0), None)
        if anchor is not None and var.micro_bs > 0:
            base = plugin.estimate_rung_vram(
                var.micro_bs,
                anchor_m=anchor.micro_bs,
                anchor_gb=float(prof[anchor.profile_key]),
                scale=scale,
                min_gb=min_job_gb,
            )
        else:
            pf_gb = perf.per_task_gb(pprof, gpu_name, var.family)
            base = float(pf_gb) if (pf_gb and pf_gb > 0) else float(var.vram_gb)
            if hasattr(plugin, "unprofiled_vram_floor"):
                base = max(base, float(plugin.unprofiled_vram_floor(var.cmd, scale, var.micro_bs or 1, base)))
    floored = max(base * float(peak_margin), min_vram_floor.get(job.name, 0.0), float(min_job_gb))
    return round(floored, 2)


def build_gpu_candidates(
    gpu_ready: list[str],
    *,
    by_name: dict[str, Job],
    variants_by_job: dict[str, list[Variant]],
    banned_rungs: dict[str, set[int]],
    ranks: dict[str, float],
    max_rank: float,
    plugin: Any,
    vram_fn: Callable[[Job, Variant, list[Variant]], float],
) -> list[dict[str, Any]]:
    """Construct planner candidate dicts for ready GPU jobs."""
    cands: list[dict[str, Any]] = []
    for nm in gpu_ready:
        j = by_name[nm]
        all_v = variants_by_job[nm]
        banned = banned_rungs.get(nm, set())
        usable = [v for v in all_v if v.micro_bs not in banned] or [all_v[-1]]
        opts = []
        for v in usable:
            cost = vram_fn(j, v, all_v)
            opts.append({
                "m": v.micro_bs,
                "a": v.grad_accum,
                "cmd": v.cmd,
                "fam": v.family,
                "pkey": v.profile_key,
                "eff": v.eff,
                "cost": cost,
                "need": cost,
                "variant": v,
            })
        cands.append({
            "name": nm,
            "prio_w": round(1.0 + 0.15 * (ranks.get(nm, 0.0) / max_rank), 4),
            "exclusive": j.exclusive,
            "card_cap": int(j.mpc or 0),
            "cores": 1.0,
            "host_ram_gb": j.host_ram_gb,
            "group": j.group,
            "model_key": plugin.model_key(j.cmd) if hasattr(plugin, "model_key") else None,
            "opts": opts,
        })
    return cands


def compute_per_process_vram_budget(
    job_name: str,
    job: Job,
    cost_gb: float,
    dev: int,
    *,
    budget_by_card: dict[int, float],
    card_totals: dict[int, float],
    total_vram_gb: float,
    max_per_card: int,
    inflight: dict[Any, dict[str, Any]],
    admit_by_dev: dict[int, list[tuple[str, float]]],
    pending: list[str],
    by_name: dict[str, Job],
    edges: dict[str, set[str]],
    done_set: set[str],
) -> float | None:
    """Split per-process `VR_VRAM_BUDGET_GB` across co-scheduled or staggered shareable lanes on `dev`."""
    eff_mpc = int(max_per_card) if int(max_per_card) > 0 else 16
    if job.cpu or job.exclusive or eff_mpc <= 1:
        return None
    card_bgt = float(budget_by_card.get(dev, card_totals.get(dev, float(total_vram_gb))))
    inflight_on_dev = [
        (str(m_d["name"]), float(m_d["cost"]))
        for m_d in inflight.values()
        if int(m_d.get("gpu", -1)) == dev
    ]
    inflight_names = {x[0] for x in inflight_on_dev}
    planned_on_dev = [
        (n_d, c_d) for (n_d, c_d) in admit_by_dev.get(dev, ()) if n_d != job_name and n_d not in inflight_names
    ]
    known = {job_name} | inflight_names | {x[0] for x in planned_on_dev}
    extra_peers: list[tuple[str, float]] = []
    rem_bgt = card_bgt - cost_gb - sum(c for _, c in inflight_on_dev) - sum(c for _, c in planned_on_dev)
    cur_lanes = 1 + len(inflight_on_dev) + len(planned_on_dev)
    for p_nm in pending:
        if cur_lanes >= eff_mpc:
            break
        if p_nm in known:
            continue
        pj = by_name[p_nm]
        if pj.cpu or pj.exclusive or not edges.get(p_nm, set()).issubset(done_set):
            continue
        p_c = float(pj.vram_gb)
        if p_c <= rem_bgt:
            extra_peers.append((p_nm, p_c))
            rem_bgt -= p_c
            cur_lanes += 1
    all_peers = inflight_on_dev + planned_on_dev + extra_peers
    if not all_peers:
        return None
    sum_other = sum(c for _, c in all_peers)
    tot_c = cost_gb + sum_other
    max_share = max(cost_gb, card_bgt - sum_other)
    prop_share = card_bgt * (cost_gb / max(1e-6, tot_c))
    return round(max(cost_gb, min(max_share, prop_share)), 2)


class GpuLockCoordinator:
    """Manages machine-wide exclusive GPU locks, NVML foreign-process guards, and cooperative preemption."""

    def __init__(
        self,
        *,
        enabled: bool,
        timeout_s: float,
        preempt: bool,
        allow_preempt: bool,
        smi_apps_fn: Callable[[], dict[int, tuple[int, float]]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.timeout_s = float(timeout_s)
        self.preempt = bool(preempt)
        self.allow_preempt = bool(allow_preempt)
        self._smi_apps_fn = smi_apps_fn or hw_mod.smi_apps
        self.held_locks: dict[int, str] = {}
        self.preempting_cards: set[int] = set()
        self.preempt_sent_for_card: dict[int, int] = {}
        self.protected_logged_card: dict[int, int] = {}
        self.wait_since: float | None = None
        self.last_log_ts: float = -1e9

    def detect_foreign_cuda_proc(
        self,
        card_g: int,
        active_jobs: dict[str, dict[str, Any]],
    ) -> tuple[int, float] | None:
        if not self.enabled:
            return None
        try:
            apps = self._smi_apps_fn() or {}
        except Exception:
            return None
        if not apps:
            return None
        own_pids: set[int] = {os.getpid()}
        own_sids: set[int] = set()
        for rec in active_jobs.values():
            p_i, s_i = int(rec.get("pid") or 0), int(rec.get("sid") or 0)
            if p_i > 0:
                own_pids.add(p_i)
            if s_i > 0:
                own_sids.add(s_i)
        worst: tuple[int, float] | None = None
        for fpid, (fg, fvram) in apps.items():
            if int(fg) != int(card_g) or float(fvram) < 0.5 or int(fpid) in own_pids:
                continue
            if own_sids and os.name == "posix":
                fsid = hw_mod.sid_of(int(fpid))
                if fsid is not None and int(fsid) in own_sids:
                    continue
            if worst is None or float(fvram) > worst[1]:
                worst = (int(fpid), float(fvram))
        return worst

    def check_incoming_preemptions(self, inflight: dict[Any, dict[str, Any]]) -> None:
        """Honor incoming cooperative GPU preemption requests from higher-priority peers."""
        if not (self.enabled and self.allow_preempt and self.held_locks):
            return
        for dev_h, lk_key_h in list(self.held_locks.items()):
            if dev_h in self.preempting_cards:
                continue
            req_h = gpu_lock_mod.check_gpu_preempt_request(lk_key_h)
            if req_h is None:
                continue
            card_metas = [m for m in inflight.values() if int(m.get("gpu", -1)) == dev_h]
            req_desc = gpu_lock_mod.format_owner_summary(req_h)
            if card_metas:
                jnames = [str(m["name"]) for m in card_metas]
                print(
                    runlog.paint(
                        f"[GPU-LOCK][PREEMPTED] Yielding {lk_key_h} to requester ({req_desc}); "
                        f"cleanly pausing {len(card_metas)} job(s) {jnames} to auto-resume after requester finishes!",
                        "yellow",
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                self.preempting_cards.add(dev_h)
                for m_p in card_metas:
                    m_p["gpu_preempted"] = True
                    ev_c = m_p.get("cancel_event")
                    if ev_c is not None:
                        ev_c.set()
            else:
                gpu_lock_mod.release_gpu_lock(self.held_locks.pop(dev_h))

    def acquire_available_cards(
        self,
        card_ids: list[int],
        *,
        running_cnt: dict[int, int],
        lead_label: str,
        active_jobs: dict[str, dict[str, Any]],
    ) -> tuple[list[int], list[int], dict[int, tuple[str, Any]]]:
        """Try to acquire OS exclusive GPU locks for idle cards. Returns `(avail_cards, probed_locks, ext_blocked)`."""
        ext_blocked: dict[int, tuple[str, Any]] = {}
        probed_locks: list[int] = []
        if not self.enabled:
            return list(card_ids), probed_locks, ext_blocked

        for g in card_ids:
            if g in self.preempting_cards:
                ext_blocked[g] = ("preempting", None)
                continue
            if running_cnt.get(g, 0) > 0:
                continue
            if g not in self.held_locks:
                ok_lk, lk_key, owner_inf = gpu_lock_mod.try_acquire_gpu_lock(
                    g,
                    owner="velarun",
                    label=lead_label,
                    allow_preempt=self.allow_preempt,
                )
                if not ok_lk:
                    ext_blocked[g] = ("lock", owner_inf)
                    if self.preempt and isinstance(owner_inf, dict) and owner_inf:
                        tpid_p = int(owner_inf.get("pid") or 0)
                        if owner_inf.get("allow_preempt", True) is False:
                            if self.protected_logged_card.get(g) != tpid_p:
                                self.protected_logged_card[g] = tpid_p
                                print(
                                    runlog.paint(
                                        f"[GPU-LOCK] Preemption requested for {lk_key}, but current holder "
                                        f"({gpu_lock_mod.format_owner_summary(owner_inf)}) set allow_preempt=False. "
                                        "Waiting politely in queue...",
                                        "yellow",
                                    ),
                                    file=sys.stderr,
                                    flush=True,
                                )
                                self.last_log_ts = time.monotonic()
                        elif tpid_p > 0 and self.preempt_sent_for_card.get(g) != tpid_p:
                            sent_p, _ = gpu_lock_mod.request_gpu_preempt(
                                lk_key,
                                requester_owner="velarun",
                                requester_label=lead_label,
                                owner_info=owner_inf,
                            )
                            if sent_p:
                                self.preempt_sent_for_card[g] = tpid_p
                                print(
                                    runlog.paint(
                                        f"[GPU-LOCK][PREEMPT] Requesting cooperative yield of {lk_key} from "
                                        f"({gpu_lock_mod.format_owner_summary(owner_inf)})...",
                                        "cyan",
                                    ),
                                    file=sys.stderr,
                                    flush=True,
                                )
                                self.last_log_ts = time.monotonic()
                    continue
                foreign_hit = self.detect_foreign_cuda_proc(g, active_jobs)
                if foreign_hit is not None:
                    gpu_lock_mod.release_gpu_lock(lk_key)
                    ext_blocked[g] = ("nvml", foreign_hit)
                    continue
                self.preempt_sent_for_card.pop(g, None)
                self.protected_logged_card.pop(g, None)
                self.held_locks[g] = lk_key
                probed_locks.append(g)

        avail_cards = [g for g in card_ids if g not in ext_blocked]
        if avail_cards:
            self.wait_since = None
        return avail_cards, probed_locks, ext_blocked

    def handle_all_blocked(
        self,
        card_ids: list[int],
        ext_blocked: dict[int, tuple[str, Any]],
        gpu_ready: list[str],
        pending: list[str],
        fail_list: list[tuple[str, str]],
        fail_set: set[str],
        on_job_done: Callable[[str, bool, float, int], None] | None,
    ) -> None:
        """Log periodic wait notices or fail blocked GPU jobs when `timeout_s` expires."""
        now_lk = time.monotonic()
        g0_b = card_ids[0]
        b_kind, b_info = ext_blocked[g0_b]
        if b_kind == "preempting":
            return
        if self.wait_since is None:
            self.wait_since = now_lk
        waited_lk = now_lk - self.wait_since
        g0_key = gpu_lock_mod.gpu_lock_key(g0_b)
        if self.timeout_s <= 0.0 or waited_lk >= self.timeout_s:
            if b_kind == "nvml":
                t_msg = gpu_lock_mod.format_timeout_message(
                    g0_key, waited_s=waited_lk, timeout_s=self.timeout_s,
                    foreign_pid=b_info[0], foreign_vram_gb=b_info[1],
                )
            else:
                t_msg = gpu_lock_mod.format_timeout_message(
                    g0_key, waited_s=waited_lk, timeout_s=self.timeout_s, owner_info=b_info,
                )
            print(runlog.paint(t_msg, "orange_red"), file=sys.stderr, flush=True)
            for nm_b in list(gpu_ready):
                if nm_b in pending:
                    pending.remove(nm_b)
                    fail_list.append((nm_b, t_msg))
                    fail_set.add(nm_b)
                    if on_job_done:
                        on_job_done(nm_b, False, waited_lk, 1)
            self.wait_since = None
        elif (now_lk - self.last_log_ts) >= 15.0:
            if b_kind == "nvml":
                w_msg = gpu_lock_mod.format_wait_message(
                    g0_key, waited_s=waited_lk, timeout_s=self.timeout_s,
                    foreign_pid=b_info[0], foreign_vram_gb=b_info[1],
                )
            else:
                w_msg = gpu_lock_mod.format_wait_message(
                    g0_key, owner_info=b_info, waited_s=waited_lk, timeout_s=self.timeout_s,
                )
            print(runlog.paint(w_msg, "yellow"), file=sys.stderr, flush=True)
            self.last_log_ts = now_lk

    def release_unused_probed(self, probed_locks: list[int], running_cnt: dict[int, int]) -> None:
        for g_p in probed_locks:
            if running_cnt.get(g_p, 0) == 0 and g_p in self.held_locks:
                gpu_lock_mod.release_gpu_lock(self.held_locks.pop(g_p))

    def release_card(self, dev: int) -> None:
        lk_key = self.held_locks.pop(dev, None)
        if lk_key is not None:
            gpu_lock_mod.release_gpu_lock(lk_key)

    def cleanup_all(self) -> None:
        for _g, lk in list(self.held_locks.items()):
            gpu_lock_mod.release_gpu_lock(lk)
        self.held_locks.clear()
        for g_pr in list(self.preempt_sent_for_card):
            gpu_lock_mod.clear_gpu_preempt_request(g_pr, requester_pid=os.getpid())
        self.preempt_sent_for_card.clear()


__all__ = [
    "GpuLockCoordinator",
    "build_gpu_candidates",
    "compute_per_process_vram_budget",
    "effective_variant_vram",
]
