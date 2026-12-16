#!/usr/bin/env python3
"""Cross-run GPU performance & throughput archive (`perf_profile.json`).

Records per-(GPU, workload shape, concurrent lanes) task durations, throughput
(`per_s` & `samples_per_s`), peak VRAM, and recent run summaries, providing
empirical & card-scaled contention factors for `velarun.scheduler`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys

from velarun.scheduler.plugin import parse_batch_value

DEFAULT_PATH = (
    os.environ.get("VR_PERF_FILE")
    or os.path.join("logs", "runner", "perf_profile.json")
)
SCHEMA = 1
MAX_RUNS = 60
_MAX_LANES = 16


def _now(now: str | None = None) -> str:
    return now or datetime.now(timezone.utc).isoformat(timespec="seconds")


def _num(x, nd: int = 3) -> float | None:
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return None


def gpu_key(name: str | None) -> str:
    s = " ".join(str(name or "GPU").split())
    return s or "GPU"


def batch_of(cmd: str) -> int | None:
    """Extract batch size token matching `DefaultTaskPlugin.shape_key` (handles `-` and `_`)."""
    return parse_batch_value(cmd)


def new_profile() -> dict:
    return {"schema": SCHEMA, "updated": None, "cards": {}, "runs": []}


def load(path: str = DEFAULT_PATH) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return new_profile()
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return new_profile()
    doc.setdefault("cards", {})
    doc.setdefault("runs", [])
    return doc


def _lanes_measured(fam: dict) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for k, v in (fam.get("lanes") or {}).items():
        try:
            lanes = int(k)
            per_s = float(v.get("per_s") or 0.0)
        except (TypeError, ValueError):
            continue
        if lanes > 0 and per_s > 0:
            out.append((lanes, per_s))
    return sorted(out)


def best_lanes(fam: dict | None) -> int | None:
    got = _lanes_measured(fam or {})
    if not got:
        return None
    return max(got, key=lambda kv: (kv[1], -kv[0]))[0]


def _card_view(profile: dict, gpu: str) -> dict:
    return (profile.get("cards") or {}).get(gpu_key(gpu)) or {}


def legacy_keys(family: str) -> list[str]:
    """Return family variants with `|B<n>` removed for legacy profile fallback."""
    parts = str(family or "").split("|")
    return [
        "|".join(parts[:i] + parts[i + 1:])
        for i, p in enumerate(parts)
        if len(p) > 1 and p[0] == "B" and p[1:].isdigit()
    ]


def _fam_data(card: dict, family: str) -> dict:
    fams = card.get("families") or {}
    for k in [family] + legacy_keys(family):
        if fams.get(k):
            return fams[k]
    return {}


def per_task_gb(profile: dict, gpu: str, family: str) -> float | None:
    v = _num(_fam_data(_card_view(profile, gpu), family).get("per_task_gb"), 2)
    return v if v and v > 0 else None


def task_seconds(profile: dict, gpu: str, family: str) -> float | None:
    fam = _fam_data(_card_view(profile, gpu), family)
    lanes = fam.get("lanes") or {}
    cands: list[str] = []
    best = best_lanes(fam)
    if best:
        cands.append(str(best))
    cands += [k for k in sorted(lanes) if k not in cands]
    for k in cands:
        v = _num((lanes.get(k) or {}).get("task_s"), 2)
        if v and v > 0:
            return v
    return None


def contention_factor(
    profile: dict | None,
    gpu: str,
    family: str,
    lanes: int,
    *,
    cost_gb: float = 0.0,
    total_gb: float = 0.0,
) -> tuple[float, bool]:
    """Estimate single-task slowdown & saturation flag when co-running `lanes` jobs on one GPU."""
    k = max(1, int(lanes or 1))
    if k == 1:
        return 1.0, False
    card = _card_view(profile, gpu) if profile else {}
    fam = _fam_data(card, family) if card else {}
    lanes_map = fam.get("lanes") or {}
    measured = _lanes_measured(fam) if fam else []
    saturated = False
    if measured:
        best_k, best_ps = max(measured, key=lambda kv: (kv[1], -kv[0]))
        cur = lanes_map.get(str(k)) or {}
        cur_ps = float(cur.get("per_s") or 0.0)
        if k > best_k and cur_ps > 0 and cur_ps < best_ps * 0.98:
            saturated = True
        base_k = 1 if "1" in lanes_map else measured[0][0]
        base_t = float((lanes_map.get(str(base_k)) or {}).get("task_s") or 0.0)
        cur_t = float(cur.get("task_s") or 0.0)
        if base_t > 0 and cur_t > 0 and base_k == 1:
            ratio = max(0.75, min(4.0, cur_t / base_t))
            return round(ratio, 3), saturated

    card_gb = float(total_gb or card.get("total_gb") or 0.0)
    light_thresh = max(4.0, 0.12 * card_gb) if card_gb > 0 else 4.0
    if float(cost_gb or 0.0) < light_thresh:
        slow = 1.0 if k <= 4 else 1.0 + 0.05 * (k - 4)
    elif k <= 4:
        slow = 1.0 + 0.08 * (k - 1)
    else:
        slow = 1.24 + 0.16 * (k - 4)
    return round(slow, 3), saturated


def record_task(
    profile: dict,
    *,
    gpu: str,
    family: str,
    lanes: int,
    task_s: float,
    batch: int | None = None,
    peak_gb: float | None = None,
    total_gb: float | None = None,
    run_id: str | None = None,
    now: str | None = None,
) -> None:
    gpu_k = gpu_key(gpu)
    card = profile.setdefault("cards", {}).setdefault(gpu_k, {"families": {}})
    card.setdefault("families", {})
    if total_gb:
        card["total_gb"] = _num(max(float(card.get("total_gb") or 0.0), float(total_gb)), 1)
    fam = card["families"].setdefault(family or "unknown", {"per_task_gb": None, "lanes": {}})
    fam.setdefault("lanes", {})
    if peak_gb and float(peak_gb) > 0:
        fam["per_task_gb"] = _num(max(float(fam.get("per_task_gb") or 0.0), float(peak_gb)), 2)
    try:
        dur = float(task_s)
    except (TypeError, ValueError):
        dur = 0.0
    if dur <= 0:
        return
    k = str(max(1, min(int(lanes or 1), _MAX_LANES)))
    b = fam["lanes"].setdefault(k, {"n": 0, "task_s": 0.0})
    n = int(b.get("n") or 0)
    mean = float(b.get("task_s") or 0.0)
    mean = (mean * n + dur) / (n + 1)
    b["n"] = n + 1
    b["task_s"] = _num(mean, 2)
    b["per_s"] = _num(float(k) / mean, 4)
    if batch:
        b["samples_per_s"] = _num(float(k) * float(batch) / mean, 3)
    fam["best_lanes"] = best_lanes(fam)
    fam["updated"] = _now(now)


def record_vram(profile: dict, *, gpu: str, family: str, gb: float) -> None:
    val = _num(gb, 2)
    if not val or val <= 0:
        return
    card = profile.setdefault("cards", {}).setdefault(gpu_key(gpu), {"families": {}})
    card.setdefault("families", {})
    fam = card["families"].setdefault(family or "unknown", {"per_task_gb": None, "lanes": {}})
    fam.setdefault("lanes", {})
    fam["per_task_gb"] = _num(max(float(fam.get("per_task_gb") or 0.0), float(val)), 2)
    fam["updated"] = _now()


def record_run(
    profile: dict,
    *,
    gpu: str,
    run_id: str | None = None,
    cards: int = 1,
    n_tasks: int = 0,
    wall_s: float = 0.0,
    families: tuple[str, ...] | list[str] = (),
    note: str | None = None,
    now: str | None = None,
) -> None:
    ts = _now(now)
    profile["schema"] = SCHEMA
    profile["updated"] = ts
    try:
        wall = float(wall_s)
    except (TypeError, ValueError):
        wall = 0.0
    profile.setdefault("runs", []).append(
        {
            "run_id": run_id or "run",
            "ts": ts,
            "gpu": gpu_key(gpu),
            "cards": int(cards or 1),
            "n_tasks": int(n_tasks or 0),
            "wall_s": _num(wall, 1),
            "tasks_per_s": _num((n_tasks or 0) / wall, 4) if wall > 0 else None,
            "families": sorted({str(f) for f in families if f})[:_MAX_LANES],
            "note": note,
        }
    )
    profile["runs"] = profile["runs"][-MAX_RUNS:]


def plan_lanes(profile: dict, gpu: str, families: list[str], budget_gb: float) -> dict[str, dict]:
    out: dict[str, dict] = {}
    card = _card_view(profile, gpu)
    for fam in families:
        fam = str(fam or "")
        if not fam or fam in out:
            continue
        data = _fam_data(card, fam)
        peak = _num(data.get("per_task_gb"), 2)
        vram_lanes = None
        if peak and peak > 0 and budget_gb:
            vram_lanes = max(1, int(float(budget_gb) // float(peak)))
        measured = best_lanes(data)
        if measured and vram_lanes:
            lanes = max(1, min(measured, vram_lanes))
            why = f"measured {measured} lanes optimal ({peak:.1f}G/job, budget {float(budget_gb):.0f}G fits {vram_lanes})"
            src = "measured"
            if measured <= 1 and vram_lanes >= 2:
                lanes = 2
                why = f"only 1 lane measured so far; exploring 2 lanes ({peak:.1f}G/job)"
                src = "explore"
        elif measured:
            lanes, why, src = measured, "measured optimal lanes", "measured"
        elif vram_lanes:
            lanes = vram_lanes
            why = f"peak {peak:.1f}G/job fits {vram_lanes} lanes in budget"
            src = "vram"
        else:
            continue
        out[fam] = {"lanes": int(lanes), "why": why, "source": src}
    return out


def concurrency_target(plan: dict[str, dict], n_cards: int = 1) -> int | None:
    if not plan:
        return None
    per_card = max(v["lanes"] for v in plan.values())
    return max(1, per_card) * max(1, int(n_cards or 1))


def render_text(profile: dict, path: str = DEFAULT_PATH, root: str | None = None) -> str:
    lines: list[str] = []
    up = profile.get("updated") or "(no measurements yet)"
    rel = path.replace(root + os.sep, "") if root and path.startswith(root) else path
    lines.append(f"Performance Profile {rel} | updated {up}")
    cards = profile.get("cards") or {}
    if not cards:
        lines.append("  (empty — populated automatically by vr-par)")
    for gpu in sorted(cards):
        c = cards[gpu]
        total = c.get("total_gb")
        lines.append(f"\n{gpu}" + (f"  {total:.1f}G" if total else ""))
        fams = c.get("families") or {}
        if not fams:
            lines.append("  (no records)")
            continue
        lines.append(f"  {'Shape':44s} {'PeakG':>6s} {'Best':>5s} {'Jobs/s':>8s} {'Samp/s':>9s}")
        for fam in sorted(fams):
            d = fams[fam]
            bl = best_lanes(d)
            bucket = (d.get("lanes") or {}).get(str(bl)) if bl else {}
            lines.append(
                f"  {fam[:44]:44s} {(d.get('per_task_gb') or 0):6.1f} "
                f"{bl or 0:5d} {(bucket.get('per_s') or 0):8.3f} "
                f"{(bucket.get('samples_per_s') or 0):9.2f}"
            )
            for lanes, per_s in _lanes_measured(d):
                b = d["lanes"][str(lanes)]
                lines.append(
                    f"    {lanes}x: {b.get('task_s') or 0:.1f}s/job * {lanes} = {per_s:.3f} jobs/s (n={b.get('n')})"
                )
    runs = profile.get("runs") or []
    if runs:
        lines.append(f"\nLast {min(10, len(runs))} runs:")
        for r in runs[-10:]:
            lines.append(
                f"  {r.get('ts', '')[:19]}  {r.get('run_id', ''):26s} "
                f"gpus={r.get('cards', 1)}  {r.get('n_tasks', 0)} jobs / "
                f"{r.get('wall_s', 0)}s = {r.get('tasks_per_s') or 0:.3f} jobs/s"
            )
    return "\n".join(lines)


def render_md(profile: dict) -> str:
    out = [
        "# Performance Profile (`perf_profile.json`)",
        "",
        f"Updated: `{profile.get('updated') or 'none'}`",
        "",
        "> Automatically maintained by `velarun` (`vr-par`).",
        "",
    ]
    for gpu in sorted(profile.get("cards") or {}):
        c = profile["cards"][gpu]
        out += [
            f"## {gpu}" + (f" ({c.get('total_gb')}G)" if c.get("total_gb") else ""),
            "",
            "| Shape | Peak GiB | Best Lanes | Throughput Curve | Samples |",
            "|---|---:|---:|---|---:|",
        ]
        for fam in sorted(c.get("families") or {}):
            d = c["families"][fam]
            bl = best_lanes(d)
            curves = " / ".join(
                f"{lanes}x {per_s:.3f}/s" for lanes, per_s in _lanes_measured(d)
            ) or "-"
            max_n = (
                max((b.get("n") or 0) for b in (d.get("lanes") or {}).values())
                if d.get("lanes")
                else 0
            )
            out.append(
                f"| `{fam}` | {d.get('per_task_gb') or 0:.1f} | {bl or 0} | {curves} | {max_n} |"
            )
        out.append("")
    runs = profile.get("runs") or []
    if runs:
        out += [
            "## Recent Runs",
            "",
            "| Time | run_id | GPUs | Jobs | Wall | Jobs/s |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for r in runs[-15:]:
            out.append(
                f"| {r.get('ts', '')[:19]} | `{r.get('run_id', '')}` | "
                f"{r.get('cards', 1)} | {r.get('n_tasks', 0)} | "
                f"{r.get('wall_s', 0)}s | {r.get('tasks_per_s') or 0:.3f} |"
            )
        out.append("")
    return "\n".join(out)


def save(profile: dict, path: str = DEFAULT_PATH, md: bool = True) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(profile, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    if md and path.endswith(".json"):
        md_path = path[:-5] + ".md"
        try:
            with open(md_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(render_md(profile) + "\n")
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect/reset cross-run performance profile.")
    ap.add_argument("--path", default=DEFAULT_PATH)
    ap.add_argument("--json", action="store_true", help="Print raw JSON profile")
    ap.add_argument("--reset", action="store_true", help="Reset profile to empty")
    a = ap.parse_args(argv)
    if a.reset:
        save(new_profile(), a.path)
        print(f"[perf] reset {a.path}")
        return 0
    doc = load(a.path)
    if a.json:
        print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
    else:
        print(render_text(doc, a.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
