#!/usr/bin/env python3
"""Clean up orphan processes left behind inside the same project workdir.

Matches processes whose `/proc/<pid>/cwd` matches `workdir` and whose command
line invokes one of the recognized project entry/worker scripts. Refuses to start
(rc=2) when a registered orchestrator process is still active.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from typing import Iterable

DEFAULT_ENTRIES: tuple[str, ...] = (
    "run.sh",
    "vr-par",
    "vr-uploader",
    "velarun.scheduler.engine",
    "velarun.storage.uploader",
)
DEFAULT_ORCHESTRATORS: tuple[str, ...] = ("run.sh",)


def _split_env(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _cmdline(pid: int) -> list[str]:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
    except OSError:
        return []
    return [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]


def _cwd(pid: int) -> str:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return ""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _parents() -> set[int]:
    """Return self and ancestor PIDs so the reaper never targets itself or parent shells."""
    seen: set[int] = set()
    pid = os.getpid()
    while pid and pid not in seen:
        seen.add(pid)
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            pid = int(fields[1])
        except (OSError, IndexError, ValueError):
            break
    return seen


def scan(
    workdir: str | None = None,
    entries: Iterable[str] | None = None,
    proc_dir: str = "/proc",
) -> list[tuple[int, str, float]]:
    """Return [(pid, matched_entry, age_seconds)] for active processes matching workdir."""
    if not os.path.isdir(proc_dir):
        return []
    skip = _parents() if proc_dir == "/proc" else {os.getpid()}
    root = os.path.realpath(workdir or os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
    ent_list = tuple(entries) if entries is not None else _split_env("VR_REAP_ENTRIES", DEFAULT_ENTRIES)
    out: list[tuple[int, str, float]] = []
    for name in os.listdir(proc_dir):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in skip or pid <= 1:
            continue
        try:
            with open(os.path.join(proc_dir, name, "cmdline"), "rb") as f:
                raw = f.read()
            args = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        except OSError:
            continue
        if not args:
            continue
        script = ""
        for a in args:
            rel = a.replace("\\", "/")
            hit = next((e for e in ent_list if rel == e or rel.endswith("/" + e)), None)
            if hit:
                script = hit
                break
        if not script:
            continue
        try:
            cwd = os.path.realpath(os.readlink(os.path.join(proc_dir, name, "cwd")))
        except OSError:
            cwd = ""
        if cwd and cwd != root:
            continue
        try:
            start = os.path.getmtime(os.path.join(proc_dir, name))
            age = max(0.0, time.time() - start)
        except OSError:
            age = 0.0
        out.append((pid, script, age))
    return sorted(out)


def _kill(pid: int, sig: int) -> bool:
    try:
        os.kill(pid, sig)
        return True
    except OSError:
        return False


def reap(procs: list[tuple[int, str, float]], timeout_s: float = 15.0) -> list[int]:
    """Send SIGTERM, wait up to timeout_s, then SIGKILL leftovers. Returns unkillable PIDs."""
    if not procs:
        return []
    pids = [p for p, _s, _a in procs]
    print(
        f"[reap] 清掉 {len(pids)} 个残留进程："
        + ", ".join(f"{s}(pid {p}, {a / 60:.0f}min)" for p, s, a in procs),
        flush=True,
    )
    for pid in pids:
        _kill(pid, signal.SIGTERM)
    t0 = time.time()
    left: list[int] = list(pids)
    while time.time() - t0 < timeout_s:
        left = [p for p in pids if _alive(p)]
        if not left:
            break
        time.sleep(0.5)
    else:
        left = [p for p in pids if _alive(p)]
    for pid in left:
        _kill(pid, signal.SIGKILL)
    if left:
        time.sleep(0.5)
        stuck = [p for p in left if _alive(p)]
        if stuck:
            print(f"[reap] !!! 杀不掉（权限？）：{stuck}", file=sys.stderr, flush=True)
            return stuck
    print(f"[reap] 已清理（{time.time() - t0:.1f}s）", flush=True)
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean up orphan project worker processes.")
    ap.add_argument("--workdir", default=os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
    ap.add_argument("--entries", default=None, help="逗号分隔的入口/worker 脚本名")
    ap.add_argument("--orchestrators", default=None, help="逗号分隔的编排器脚本名")
    ap.add_argument("--dry", action="store_true", help="只列出，不杀")
    ap.add_argument("--probe", action="store_true", help="只报告（有活进程退出码 1）")
    args = ap.parse_args(argv)
    if not os.path.isdir("/proc"):
        if not args.probe:
            print("[reap] 非 Linux（没有 /proc）：跳过残留进程清理", flush=True)
        return 3
    ent = (
        tuple(x.strip() for x in args.entries.split(",") if x.strip())
        if args.entries
        else _split_env("VR_REAP_ENTRIES", DEFAULT_ENTRIES)
    )
    orch = (
        tuple(x.strip() for x in args.orchestrators.split(",") if x.strip())
        if args.orchestrators
        else _split_env("VR_REAP_ORCHESTRATORS", DEFAULT_ORCHESTRATORS)
    )
    procs = scan(workdir=args.workdir, entries=ent)
    if not procs:
        print("[reap] 没有残留进程", flush=True)
        return 0
    if args.probe or args.dry:
        for pid, script, age in procs:
            print(f"[reap] {script} pid={pid} 已运行 {age / 60:.1f}min", flush=True)
        return 1 if args.probe else 0
    live_orch = [p for p in procs if p[1] in orch]
    if live_orch:
        pid, script, age = live_orch[0]
        print(
            f"[reap] !!! 上一轮还在跑（{script} pid={pid}，{age / 60:.0f}min）："
            f"确认不要了再结束它重来，避免抢卡/覆盖产物。",
            file=sys.stderr,
            flush=True,
        )
        return 2
    stuck = reap(procs)
    return 4 if stuck else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
