"""DAG construction, critical-path ranking, HBM contention modeling, Pareto vector bin-packing, and makespan rollout."""
from __future__ import annotations

from typing import Any, Iterable

from velarun.scheduler import perf
from velarun.scheduler.manifest import Job
from velarun.scheduler.plugin import DefaultTaskPlugin, TaskPlugin


def _norm_rel(p: str) -> str:
    return str(p or "").strip().replace("\\", "/").lstrip("./").rstrip("/")


def _attr_csv(val: Any) -> list[str]:
    if not val:
        return []
    if isinstance(val, (list, tuple, set)):
        return [_norm_rel(str(x)) for x in val if str(x).strip()]
    return [_norm_rel(x) for x in str(val).split(",") if x.strip()]


def build_edges(
    jobs: Iterable[tuple[str, float, str] | Job],
    attrs: dict[str, dict[str, Any]] | None = None,
    plugin: TaskPlugin | None = None,
) -> dict[str, set[str]]:
    """Build `{job_name: set_of_upstream_job_names}` from explicit `after=` and `wait=`->`out=` inference."""
    plug = plugin or DefaultTaskPlugin()
    attrs_map = attrs or {}
    job_objs: list[Job] = []
    names: set[str] = set()
    for item in jobs:
        if isinstance(item, Job):
            job_objs.append(item)
            names.add(item.name)
        else:
            name, vram, cmd = item
            ad = dict(attrs_map.get(name) or {})
            job_objs.append(
                Job(
                    name=str(name),
                    vram_gb=float(vram),
                    cmd=str(cmd),
                    wait=_attr_csv(ad.get("wait")),
                    after=_attr_csv(ad.get("after")),
                    out=_norm_rel(ad.get("out", "")),
                    cpu=str(ad.get("cpu", "")).lower() in ("1", "true", "yes"),
                    attrs={k: str(v) for k, v in ad.items()},
                )
            )
            names.add(str(name))

    producers: list[tuple[str, str]] = []
    for j in job_objs:
        out_p = _norm_rel(j.out or plug.output_of(j))
        if out_p:
            producers.append((out_p, j.name))
        for d in j.done:
            dn = _norm_rel(d)
            if dn:
                producers.append((dn, j.name))

    edges: dict[str, set[str]] = {j.name: set() for j in job_objs}
    for j in job_objs:
        ad = attrs_map.get(j.name) or {}
        after_list = list(j.after) + _attr_csv(ad.get("after"))
        for up in after_list:
            if up in names and up != j.name:
                edges[j.name].add(up)
        wait_list = list(j.wait) + _attr_csv(ad.get("wait"))
        for wp in wait_list:
            if not wp:
                continue
            for out_p, prod_name in producers:
                if prod_name == j.name:
                    continue
                if wp == out_p or wp.startswith(out_p + "/"):
                    edges[j.name].add(prod_name)
    return edges


def estimates_s(
    jobs: Iterable[tuple[str, float, str] | Job],
    perf_profile: dict | None,
    gpu_name: str,
    families: dict[str, str],
    *,
    default_s: float = 120.0,
) -> dict[str, float]:
    """Estimate single-job duration (seconds) from `perf_profile` or fallback default."""
    out: dict[str, float] = {}
    for item in jobs:
        name = item.name if isinstance(item, Job) else str(item[0])
        fam = families.get(name, "")
        est = perf.task_seconds(perf_profile, gpu_name, fam) if (perf_profile and fam) else None
        out[name] = float(est) if (est and est > 0) else float(default_s)
    return out


def ranks_s(edges: dict[str, set[str]], est: dict[str, float]) -> dict[str, float]:
    """Compute bottom-level critical path rank (HEFT upward rank) for each node in the DAG."""
    children: dict[str, list[str]] = {u: [] for u in edges}
    for v, ups in edges.items():
        children.setdefault(v, [])
        for u in ups:
            children.setdefault(u, []).append(v)

    memo: dict[str, float] = {}
    visiting: set[str] = set()

    def _dfs(node: str) -> float:
        if node in memo:
            return memo[node]
        if node in visiting:
            return float(est.get(node, 0.0))
        visiting.add(node)
        best_child = max((_dfs(c) for c in children.get(node, ())), default=0.0)
        visiting.remove(node)
        val = float(est.get(node, 0.0)) + best_child
        memo[node] = val
        return val

    for n in edges:
        _dfs(n)
    return memo


def lane_slowdown(
    lanes: int,
    *,
    cost_gb: float = 0.0,
    total_gb: float = 0.0,
    perf_profile: dict | None = None,
    gpu_name: str = "",
    family: str = "",
) -> tuple[float, bool]:
    """HBM bandwidth-sharing contention slowdown & saturation check for `lanes` co-running jobs."""
    return perf.contention_factor(
        perf_profile,
        gpu_name,
        family,
        lanes,
        cost_gb=cost_gb,
        total_gb=total_gb,
    )


def lane_marginal_weight(
    lanes: int,
    *,
    cost_gb: float = 0.0,
    total_gb: float = 0.0,
    perf_profile: dict | None = None,
    gpu_name: str = "",
    family: str = "",
) -> float:
    """Effective throughput multiplier `1 / slowdown(lanes)` with saturation dampening."""
    slow, sat = lane_slowdown(
        lanes,
        cost_gb=cost_gb,
        total_gb=total_gb,
        perf_profile=perf_profile,
        gpu_name=gpu_name,
        family=family,
    )
    eff = 1.0 / max(0.5, slow)
    return eff * 0.88 if sat else eff


LARGE_EVAL_AGG_TPUT: tuple[float, ...] = (0.0, 1.0, 1.6, 1.95, 2.2)


def _hbm_eval_agg_tput(k: int, curve: tuple[float, ...] = LARGE_EVAL_AGG_TPUT) -> float:
    if k <= 0:
        return 0.0
    if k < len(curve):
        return float(curve[k])
    return float(curve[-1]) + 0.15 * float(k - (len(curve) - 1))


def _solve_card_pack(
    cands: list[dict[str, Any]],
    *,
    acct_rem: float,
    free_rem: float,
    slot_cap: int,
    cpu_rem: float | None = None,
    ram_rem: float | None = None,
    group_rem: dict[str, int] | None = None,
    running_on_card: int = 0,
    running_models: set[str] | None = None,
    running_model_counts: dict[str, int] | None = None,
    max_same_model_per_card: int = 0,
    card_total_gb: float = 0.0,
    perf_profile: dict | None = None,
    gpu_name: str = "",
    beam_width: int = 128,
    large_eval_agg_tput: tuple[float, ...] = LARGE_EVAL_AGG_TPUT,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Multi-dimensional Pareto beam-search vector bin-packing for one GPU card.

    Jointly packs:
      - VRAM accounting (`acct_rem`) and live free VRAM (`free_rem`)
      - Host RAM (`ram_rem`, optional)
      - CPU cores (`cpu_rem`, optional)
      - Per-card concurrency (`slot_cap`), per-job `card_cap` (`mpc`), `max_same_model_per_card`, and `exclusive` GPU lock
      - Per-group caps (`group_rem`, optional)
      - Model affinity bonus & HBM contention-adjusted aggregate throughput
    """
    if not cands or slot_cap <= 0:
        return []
    acct_budget = max(0.0, float(acct_rem))
    free_budget = max(0.0, float(free_rem))
    cpu_budget = None if cpu_rem is None else max(0.0, float(cpu_rem))
    ram_budget = None if ram_rem is None else max(0.0, float(ram_rem))
    g_caps = dict(group_rem or {})
    base_models = set(running_models or ())
    base_model_counts: dict[str, int] = {str(k): int(v) for k, v in (running_model_counts or {}).items() if int(v) > 0}
    for _bm in base_models:
        base_model_counts.setdefault(_bm, 1)
    same_model_cap = max(0, int(max_same_model_per_card))

    def _eval_score(picked: list[tuple[dict[str, Any], dict[str, Any]]]) -> float:
        if not picked:
            return 0.0
        total_lanes = running_on_card + len(picked)
        raw_val = 0.0
        models_seen = set(base_models)
        affinity_bonus = 0.0
        n_large_eval = 0
        for c, opt in picked:
            prio = float(c.get("prio_w", 1.0))
            eff = float(opt.get("eff", 1.0))
            fam = str(opt.get("fam") or "")
            is_large_eval = ("#eval" in fam) and any(
                tag in fam for tag in ("7B", "8B", "9B", "14B", "16B", "32B", "70B")
            )
            if is_large_eval:
                n_large_eval += 1
            mw = lane_marginal_weight(
                total_lanes,
                cost_gb=float(opt.get("cost", 0.0)),
                total_gb=card_total_gb,
                perf_profile=perf_profile,
                gpu_name=gpu_name,
                family=fam,
            )
            raw_val += prio * eff * mw
            mk = c.get("model_key")
            if mk:
                if mk in models_seen:
                    affinity_bonus += 0.03 * prio
                else:
                    models_seen.add(mk)
        if n_large_eval > 1:
            # Apply HBM bandwidth contention damping across concurrent >=7B eval lanes
            hbm_scale = _hbm_eval_agg_tput(n_large_eval, large_eval_agg_tput) / float(n_large_eval)
            raw_val *= max(0.5, min(1.0, hbm_scale))
        return raw_val + affinity_bonus

    # Sort candidates by priority descending so beam explores highest-rank jobs first
    ordered = sorted(cands, key=lambda c: (-float(c.get("prio_w", 1.0)), str(c.get("name", ""))))

    # Each beam entry: dict for clarity & zero tuple-index bugs
    beam: list[dict[str, Any]] = [{
        "score": 0.0,
        "acct": 0.0,
        "free": 0.0,
        "cpu": 0.0,
        "ram": 0.0,
        "picked": [],
        "has_excl": False,
        "min_card_cap": slot_cap,
        "groups": {},
        "models": {},
    }]

    for cand in ordered:
        is_excl = bool(cand.get("exclusive", False))
        cand_cap = int(cand.get("card_cap") or 0)
        cores = float(cand.get("cores", 1.0))
        ram_need = float(cand.get("host_ram_gb", 0.0))
        grp = str(cand.get("group") or "")
        cand_mk = str(cand.get("model_key") or "")
        opts = list(cand.get("opts") or [])
        if not opts:
            continue

        next_beam = list(beam)
        for st in beam:
            n_now = len(st["picked"])
            total_after = running_on_card + n_now + 1
            if n_now + 1 > slot_cap:
                continue
            if st["has_excl"]:
                continue
            if is_excl and (running_on_card > 0 or n_now > 0):
                continue
            eff_cap = min(st["min_card_cap"], cand_cap) if cand_cap > 0 else st["min_card_cap"]
            if eff_cap > 0 and total_after > eff_cap:
                continue
            if cpu_budget is not None and (st["cpu"] + cores) > cpu_budget + 1e-6:
                continue
            if ram_budget is not None and ram_need > 0 and (st["ram"] + ram_need) > ram_budget + 1e-6:
                continue
            if grp and grp in g_caps:
                used_g = int(st["groups"].get(grp, 0))
                if used_g + 1 > g_caps[grp]:
                    continue
            if cand_mk and same_model_cap > 0:
                used_m = int(base_model_counts.get(cand_mk, 0)) + int(st["models"].get(cand_mk, 0))
                if used_m + 1 > same_model_cap:
                    continue

            for opt in opts:
                c_acct = float(opt.get("cost", 0.0))
                c_free = float(opt.get("need", c_acct))
                if st["acct"] + c_acct > acct_budget + 1e-6:
                    continue
                if st["free"] + c_free > free_budget + 1e-6:
                    continue
                new_picked = st["picked"] + [(cand, opt)]
                new_groups = dict(st["groups"])
                if grp:
                    new_groups[grp] = new_groups.get(grp, 0) + 1
                new_models = dict(st["models"])
                if cand_mk:
                    new_models[cand_mk] = new_models.get(cand_mk, 0) + 1
                next_beam.append({
                    "score": _eval_score(new_picked),
                    "acct": st["acct"] + c_acct,
                    "free": st["free"] + c_free,
                    "cpu": st["cpu"] + cores,
                    "ram": st["ram"] + ram_need,
                    "picked": new_picked,
                    "has_excl": st["has_excl"] or is_excl,
                    "min_card_cap": eff_cap,
                    "groups": new_groups,
                    "models": new_models,
                })

        # Pareto-pruned beam retention: drop strictly dominated states before capping at `beam_width`
        next_beam.sort(key=lambda s: (-s["score"], s["acct"], s["free"], -len(s["picked"])))
        deduped: list[dict[str, Any]] = []
        seen_sigs: set[tuple[tuple[str, int], ...]] = set()
        for s in next_beam:
            sig = tuple((c["name"], int(o.get("m", 0))) for c, o in s["picked"])
            if sig in seen_sigs:
                continue
            dominated = False
            for k in deduped:
                if (
                    k["score"] >= s["score"] - 1e-9
                    and k["acct"] <= s["acct"] + 1e-6
                    and k["free"] <= s["free"] + 1e-6
                    and k["cpu"] <= s["cpu"] + 1e-6
                    and k["ram"] <= s["ram"] + 1e-6
                    and (not k["has_excl"] or s["has_excl"])
                    and k["min_card_cap"] >= s["min_card_cap"]
                    and k["groups"] == s["groups"]
                    and (same_model_cap <= 0 or k["models"] == s["models"])
                ):
                    dominated = True
                    break
            if dominated:
                continue
            seen_sigs.add(sig)
            deduped.append(s)
            if len(deduped) >= max(4, int(beam_width)):
                break
        beam = deduped

    best = max(beam, key=lambda s: (s["score"], len(s["picked"]), -s["acct"]))
    return list(best["picked"])


def make_span(
    jobs: Iterable[tuple[str, float, str] | Job],
    edges: dict[str, set[str]],
    est: dict[str, float],
    costs: dict[str, float],
    gpus_list: list[int],
    total_vram: float,
    *,
    attrs: dict[str, dict[str, Any]] | None = None,
    max_per_card: int = 0,
    perf_profile: dict | None = None,
    gpu_name: str = "",
    families: dict[str, str] | None = None,
) -> tuple[float, dict[str, tuple[int, float, float]]]:
    """Event-driven DAG makespan simulator across GPUs and CPU pool.

    Returns `(makespan_s, {job_name: (gpu_idx_or_neg1, start_s, end_s)})`.
    """
    attrs_map = attrs or {}
    fams = families or {}
    job_names: list[str] = []
    is_cpu: dict[str, bool] = {}
    is_excl: dict[str, bool] = {}
    for item in jobs:
        if isinstance(item, Job):
            nm = item.name
            cpu_f = item.cpu or float(costs.get(nm, item.vram_gb)) <= 0.0
            excl_f = item.exclusive
        else:
            nm = str(item[0])
            ad = attrs_map.get(nm) or {}
            cpu_f = str(ad.get("cpu", "")).lower() in ("1", "true", "yes") or float(costs.get(nm, item[1])) <= 0.0
            excl_f = str(ad.get("exclusive", "")).lower() in ("1", "true", "yes")
        job_names.append(nm)
        is_cpu[nm] = cpu_f
        is_excl[nm] = excl_f

    rk = ranks_s(edges, est)
    pending = set(job_names)
    done: set[str] = set()
    # Active entries: (end_t, job_name, dev, cost)
    running: list[tuple[float, str, int, float]] = []
    place: dict[str, tuple[int, float, float]] = {}
    card_list = list(gpus_list) if gpus_list else [0]
    card_used: dict[int, float] = {g: 0.0 for g in card_list}
    card_cnt: dict[int, int] = {g: 0 for g in card_list}
    card_excl: dict[int, bool] = {g: False for g in card_list}
    now = 0.0

    while pending or running:
        # Try admitting ready jobs at `now`
        ready = sorted(
            (n for n in pending if edges.get(n, set()).issubset(done)),
            key=lambda n: (-rk.get(n, 0.0), -float(costs.get(n, 0.0)), n),
        )
        admitted_any = False
        for nm in ready:
            dur = max(0.0, float(est.get(nm, 1.0)))
            if is_cpu[nm]:
                pending.remove(nm)
                end_t = now + dur
                running.append((end_t, nm, -1, 0.0))
                place[nm] = (-1, round(now, 3), round(end_t, 3))
                admitted_any = True
                continue

            cost = max(0.0, float(costs.get(nm, 0.0)))
            # Pick best feasible card (least loaded / best contention-adjusted end time)
            best_g: int | None = None
            best_key: tuple[float, float] | None = None
            for g in card_list:
                if card_excl[g]:
                    continue
                if is_excl[nm] and card_cnt[g] > 0:
                    continue
                if max_per_card > 0 and card_cnt[g] >= max_per_card:
                    continue
                if card_cnt[g] > 0 and (card_used[g] + cost) > float(total_vram) + 1e-6:
                    continue
                if card_cnt[g] == 0 and cost > float(total_vram) + 1e-6:
                    # Allow solo execution even if declared cost slightly exceeds total_vram
                    pass
                slow, _ = lane_slowdown(
                    card_cnt[g] + 1,
                    cost_gb=cost,
                    total_gb=total_vram,
                    perf_profile=perf_profile,
                    gpu_name=gpu_name,
                    family=fams.get(nm, ""),
                )
                key = (dur * slow, card_used[g])
                if best_key is None or key < best_key:
                    best_key = key
                    best_g = g

            if best_g is not None:
                pending.remove(nm)
                slow, _ = lane_slowdown(
                    card_cnt[best_g] + 1,
                    cost_gb=cost,
                    total_gb=total_vram,
                    perf_profile=perf_profile,
                    gpu_name=gpu_name,
                    family=fams.get(nm, ""),
                )
                end_t = now + dur * slow
                card_used[best_g] += cost
                card_cnt[best_g] += 1
                if is_excl[nm]:
                    card_excl[best_g] = True
                running.append((end_t, nm, best_g, cost))
                place[nm] = (best_g, round(now, 3), round(end_t, 3))
                admitted_any = True

        if not running:
            if pending:
                # Cycle fallback: force-release one pending job so simulation terminates
                nm = sorted(pending)[0]
                pending.remove(nm)
                done.add(nm)
                place[nm] = (-1, round(now, 3), round(now, 3))
            continue

        if not admitted_any or not pending:
            next_t = min(item[0] for item in running)
            now = next_t
            still: list[tuple[float, str, int, float]] = []
            for end_t, nm, dev, cost in running:
                if end_t <= now + 1e-9:
                    done.add(nm)
                    if dev >= 0:
                        card_used[dev] = max(0.0, card_used[dev] - cost)
                        card_cnt[dev] = max(0, card_cnt[dev] - 1)
                        if card_cnt[dev] == 0:
                            card_excl[dev] = False
                else:
                    still.append((end_t, nm, dev, cost))
            running = still

    span = max((end for _, _, end in place.values()), default=0.0)
    return round(span, 3), place


def rollout_makespan(
    wave: list[tuple[int, dict[str, Any], dict[str, Any]]],
    *,
    all_remaining: list[dict[str, Any]],
    cards: list[int],
    card_total_gb: dict[int, float],
    edges: dict[str, set[str]] | None = None,
    perf_profile: dict | None = None,
    gpu_name: str = "",
) -> float:
    """Estimate end-to-end remaining makespan (seconds) when admitting `wave` now."""
    est_map: dict[str, float] = {}
    cost_map: dict[str, float] = {}
    fam_map: dict[str, str] = {}
    jobs_list: list[tuple[str, float, str]] = []
    chosen_opt_by_name = {c["name"]: opt for _, c, opt in wave}
    for c in all_remaining:
        nm = str(c["name"])
        opt = chosen_opt_by_name.get(nm) or (c.get("opts") or [{}])[0]
        eff = max(0.1, float(opt.get("eff", 1.0)))
        base_dur = max(1.0, float(c.get("est_s", 60.0)))
        est_map[nm] = base_dur / eff
        cost_map[nm] = float(opt.get("cost", c.get("vram_gb", 0.0)))
        fam_map[nm] = str(opt.get("fam") or "")
        jobs_list.append((nm, cost_map[nm], ""))
    tot_vram = min(card_total_gb.values()) if card_total_gb else 24.0
    span, _ = make_span(
        jobs_list,
        edges or {},
        est_map,
        cost_map,
        list(cards),
        tot_vram,
        perf_profile=perf_profile,
        gpu_name=gpu_name,
        families=fam_map,
    )
    return span


def plan_admit(
    ready_cands: list[dict[str, Any]],
    *,
    cards: list[int],
    acct_rem_by_card: dict[int, float],
    free_rem_by_card: dict[int, float],
    slot_cap_by_card: dict[int, int],
    running_cnt_by_card: dict[int, int],
    running_models_by_card: dict[int, set[str]],
    card_total_gb: dict[int, float],
    running_model_counts_by_card: dict[int, dict[str, int]] | None = None,
    max_same_model_per_card: int = 0,
    cpu_rem: float | None = None,
    ram_rem: float | None = None,
    group_rem: dict[str, int] | None = None,
    perf_profile: dict | None = None,
    gpu_name: str = "",
    enable_rollout: bool = True,
    edges: dict[str, set[str]] | None = None,
) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
    """Select an admission wave `[(gpu_idx, cand, chosen_opt), ...]` across all available GPUs."""
    ordered_cards = sorted(
        cards,
        key=lambda g: (
            running_cnt_by_card.get(g, 0) > 0,
            -min(acct_rem_by_card.get(g, 0.0), free_rem_by_card.get(g, 0.0)),
            g,
        ),
    )

    def _pack_with_caps(cap_override: int | None = None, fair_spread: bool = True) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
        remaining = list(ready_cands)
        cur_cpu = cpu_rem
        cur_ram = ram_rem
        cur_groups = dict(group_rem or {})
        out: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        n_cards = len(ordered_cards)
        for idx_c, g in enumerate(ordered_cards):
            if not remaining:
                break
            cap = int(slot_cap_by_card.get(g, 0))
            if cap_override is not None:
                cap = min(cap, int(cap_override))
            if fair_spread and n_cards > 1:
                rem_cards = max(1, n_cards - idx_c)
                fair_cap = (len(remaining) + rem_cards - 1) // rem_cards
                cap = min(cap, max(1, fair_cap))
            if cap <= 0:
                continue
            picked = _solve_card_pack(
                remaining,
                acct_rem=acct_rem_by_card.get(g, 0.0),
                free_rem=free_rem_by_card.get(g, 0.0),
                slot_cap=cap,
                cpu_rem=cur_cpu,
                ram_rem=cur_ram,
                group_rem=cur_groups,
                running_on_card=running_cnt_by_card.get(g, 0),
                running_models=running_models_by_card.get(g, set()),
                running_model_counts=(running_model_counts_by_card or {}).get(g),
                max_same_model_per_card=max_same_model_per_card,
                card_total_gb=card_total_gb.get(g, 0.0),
                perf_profile=perf_profile,
                gpu_name=gpu_name,
            )
            if not picked:
                continue
            picked_names = {c["name"] for c, _ in picked}
            for c, opt in picked:
                out.append((g, c, opt))
                if cur_cpu is not None:
                    cur_cpu = max(0.0, cur_cpu - float(c.get("cores", 1.0)))
                if cur_ram is not None:
                    cur_ram = max(0.0, cur_ram - float(c.get("host_ram_gb", 0.0)))
                grp = str(c.get("group") or "")
                if grp and grp in cur_groups:
                    cur_groups[grp] = max(0, cur_groups[grp] - 1)
            remaining = [c for c in remaining if c["name"] not in picked_names]
        return out

    base_wave = _pack_with_caps(cap_override=None, fair_spread=True)
    if (not enable_rollout) or len(base_wave) <= 1 or not any("est_s" in c for c in ready_cands):
        return base_wave

    candidates: list[list[tuple[int, dict[str, Any], dict[str, Any]]]] = [base_wave]
    solo_wave = _pack_with_caps(cap_override=1, fair_spread=True)
    if solo_wave and solo_wave != base_wave:
        candidates.append(solo_wave)
    if len(base_wave) > 1:
        candidates.append(base_wave[:-1])

    best_wave = base_wave
    best_span = rollout_makespan(
        base_wave,
        all_remaining=ready_cands,
        cards=ordered_cards,
        card_total_gb=card_total_gb,
        edges=edges,
        perf_profile=perf_profile,
        gpu_name=gpu_name,
    )
    tol = max(1.0, 0.002 * best_span)
    for w in candidates[1:]:
        sp = rollout_makespan(
            w,
            all_remaining=ready_cands,
            cards=ordered_cards,
            card_total_gb=card_total_gb,
            edges=edges,
            perf_profile=perf_profile,
            gpu_name=gpu_name,
        )
        if sp < best_span - tol:
            best_span = sp
            best_wave = w
    return best_wave
