"""Console printing primitives: ANSI coloring, status tags, bars, and duration formatting.

Controlled by VR_COLOR, NO_COLOR, TERM=dumb, and TTY/TMUX/COLAB detection.
"""
from __future__ import annotations

import os
import sys

_COLOR = {
    "dim": "2",
    "bold": "1",
    "red": "31",
    "bold_red": "1;31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "bold_blue": "1;34",
    "magenta": "35",
    "bold_magenta": "1;35",
    "cyan": "36",
}

_LEVELS = (("[warn]", "yellow"), ("[ok]", "green"), ("[FAIL]", "red"))


def _auto() -> bool:
    v = (os.environ.get("VR_COLOR") or "").strip().lower()
    if v:
        return v not in ("0", "false", "no", "off")
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    return (
        sys.stdout.isatty()
        or "TMUX" in os.environ
        or os.environ.get("IS_COLAB") == "1"
        or os.environ.get("VR_COLAB_WATCHDOG") == "1"
    )


ON = _auto()


def paint(text: str, color: str) -> str:
    return f"\x1b[0m\x1b[{_COLOR[color]}m{text}\x1b[0m" if ON else text


def tag(name: str) -> str:
    return paint(f"[{name}]", "cyan")


def line(msg: str) -> str:
    for prefix, color in _LEVELS:
        if msg.startswith(prefix):
            return paint(prefix, color) + msg[len(prefix):]
    return msg


def ok(msg: str) -> str:
    return paint("[ok]", "green") + " " + msg


def warn(msg: str) -> str:
    return paint("[warn]", "yellow") + " " + msg


def fail(msg: str) -> str:
    return paint("[fail]", "red") + " " + msg


def hms(sec: float) -> str:
    s = int(max(sec, 0))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def bar(frac: float, width: int = 10) -> str:
    n = int(min(max(frac, 0.0), 1.0) * width)
    done = paint("█" * n, "cyan") if n else ""
    rest = "░" * (width - n)
    return done + (paint(rest, "dim") if rest else "")


def delta(now: float, prev: float | None, eps: float = 2e-3) -> str:
    if not prev or prev <= 0 or now != now:
        return paint("·", "dim")
    rel = (now - prev) / prev
    if rel < -eps:
        return paint(f"↓{abs(rel) * 100:.1f}%", "green")
    if rel > eps:
        return paint(f"↑{rel * 100:.1f}%", "red")
    return paint("→", "yellow")
