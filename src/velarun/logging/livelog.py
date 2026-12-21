"""Live terminal event markers (fail / retry / recovered / info) with counters."""
from __future__ import annotations

import os
import sys

from velarun.logging import runlog

_GLYPH = {
    "fail": "✘ 失败",
    "warn": "⚠ 重试中",
    "recover": "✔ 已恢复",
    "info": "·",
    "good": "✔",
}
_COLOR = {
    "fail": "red",
    "warn": "orange_red",
    "recover": "dim",
    "info": "cyan",
    "good": "green",
}
_ASCII = {
    "fail": "FAIL",
    "warn": "WARN",
    "recover": "OK",
    "info": "--",
    "good": "OK",
}

_counts = {"fail": 0, "warn": 0, "recover": 0}
_unicode = (
    sys.stdout.isatty()
    or "TMUX" in os.environ
    or os.environ.get("IS_COLAB") == "1"
    or os.environ.get("VR_COLAB_WATCHDOG") == "1"
)


def _emit(kind: str, msg: str) -> None:
    head = _GLYPH[kind] if _unicode else _ASCII[kind]
    print(f"{runlog.paint(head, _COLOR[kind])} {msg}", flush=True)


def info(msg: str) -> None:
    _emit("info", msg)


def warn(msg: str) -> None:
    _counts["warn"] += 1
    _emit("warn", msg)


def recovered(what: str, attempt: int | None = None, note: str = "") -> None:
    _counts["recover"] += 1
    tail = f"（第 {attempt} 次成功）" if attempt else ""
    _emit("recover", f"{what}{tail}{note}")


def fail(msg: str) -> None:
    _counts["fail"] += 1
    _emit("fail", msg)


def counts_line() -> str:
    c = _counts
    return f"失败 {c['fail']} · 重试中 {c['warn']} · 已恢复 {c['recover']}"


def counts() -> dict[str, int]:
    return dict(_counts)


def reset() -> None:
    _counts["fail"] = 0
    _counts["warn"] = 0
    _counts["recover"] = 0


def summary(prefix: str = "") -> None:
    c = _counts
    msg = f"{prefix}失败 {c['fail']} 项 · 重试 {c['warn']} 次 · 已恢复 {c['recover']} 次"
    _emit("fail" if c["fail"] else "good", msg)
