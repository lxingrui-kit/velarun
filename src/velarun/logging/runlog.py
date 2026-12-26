"""Console printing primitives: ANSI coloring, status tags, bars, and duration formatting.

Enabled by default (including Colab/non-TTY subprocess pipes); disable via VR_COLOR=0, NO_COLOR, or TERM=dumb.
"""
from __future__ import annotations

import os
import re
import sys
import threading

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_PRINT_LOCK = threading.Lock()


def atomic_print(msg: str, *, file: object | None = None) -> None:
    """Write a complete line + newline atomically under a lock so concurrent threads never interleave mid-line."""
    stream = sys.stdout if file is None else file
    payload = f"{msg}\n"
    with _PRINT_LOCK:
        stream.write(payload)  # type: ignore[union-attr]
        stream.flush()  # type: ignore[union-attr]


def _max_console_width() -> int:
    raw = (os.environ.get("VR_MAX_LINE_WIDTH") or "").strip()
    if raw.isdigit() and int(raw) >= 40:
        return int(raw)
    return 140


MAX_CONSOLE_WIDTH = _max_console_width()


def _effective_max_width(max_len: int | None) -> int:
    if max_len is not None:
        return max(16, int(max_len))
    raw = (os.environ.get("VR_MAX_LINE_WIDTH") or "").strip()
    if raw.isdigit() and int(raw) >= 40:
        return int(raw)
    return max(16, int(MAX_CONSOLE_WIDTH))


def _apply_sgr(active: list[str], seq: str) -> None:
    """Update active ANSI SGR escape stack for one `\\x1b[...m` sequence."""
    params = seq[2:-1]
    if not params or params == "0":
        active.clear()
    elif params.startswith("0;"):
        active.clear()
        rest = params[2:]
        if rest:
            active.append(f"\x1b[{rest}m")
    else:
        active.append(seq)


def _wrap_single_line(body: str, lim: int, indent: str) -> str:
    if len(_ANSI_RE.sub("", body)) <= lim:
        return body

    chars: list[str] = []
    prefix_ansi: list[str] = []
    state_before_prefix: list[str] = []
    active: list[str] = []
    pending_ansi: list[str] = []
    state_at_pending_start = ""

    pos = 0
    for m in _ANSI_RE.finditer(body):
        seg = body[pos : m.start()]
        for ch in seg:
            if pending_ansi:
                prefix_ansi.append("".join(pending_ansi))
                state_before_prefix.append(state_at_pending_start)
                pending_ansi.clear()
            else:
                prefix_ansi.append("")
                state_before_prefix.append("".join(active))
            chars.append(ch)
        if not pending_ansi:
            state_at_pending_start = "".join(active)
        seq = m.group(0)
        pending_ansi.append(seq)
        _apply_sgr(active, seq)
        pos = m.end()

    for ch in body[pos:]:
        if pending_ansi:
            prefix_ansi.append("".join(pending_ansi))
            state_before_prefix.append(state_at_pending_start)
            pending_ansi.clear()
        else:
            prefix_ansi.append("")
            state_before_prefix.append("".join(active))
        chars.append(ch)

    trailing_ansi = "".join(pending_ansi)
    state_after_all = "".join(active)
    prefix_ansi.append(trailing_ansi)
    state_before_prefix.append(state_at_pending_start if pending_ansi else state_after_all)

    plain = "".join(chars)
    n = len(plain)
    if n <= lim:
        return body

    indent_vis = len(_ANSI_RE.sub("", indent))
    eff_indent = indent if indent_vis < lim - 4 else ""
    cont_lim = max(4, lim - (indent_vis if eff_indent else 0))

    lines: list[str] = []
    cur = 0
    first = True
    while cur < n:
        budget = lim if first else cont_lim
        if n - cur <= budget:
            cut = n
            next_cur = n
        else:
            min_cut = cur + max(1, budget // 3)
            cut = -1
            next_cur = -1
            # 1) Prefer ' | ' (place '| ...' cleanly on the indented continuation line)
            idx = plain.rfind(" | ", min_cut, min(n, cur + budget + 3))
            if idx > cur and idx <= cur + budget:
                cut = idx
                next_cur = idx + 1
            # 2) Next prefer ', ' or '; ' (keep punctuation on current line)
            if cut < 0:
                for delim in (", ", "; "):
                    idx = plain.rfind(delim, min_cut, min(n, cur + budget + 1))
                    if idx > cur and (idx + 1) <= cur + budget:
                        cut = idx + 1
                        next_cur = idx + 2
                        break
            # 3) Next prefer any space ' '
            if cut < 0:
                idx = plain.rfind(" ", cur + 1, min(n, cur + budget + 1))
                if idx > cur and idx <= cur + budget:
                    cut = idx
                    next_cur = idx + 1
            # 4) Hard column wrap fallback (zero characters dropped)
            if cut < 0:
                cut = cur + budget
                next_cur = cut

        buf: list[str] = []
        if not first:
            if eff_indent:
                buf.append(eff_indent)
            entry_sgr = state_before_prefix[cur]
            if entry_sgr and not (
                prefix_ansi[cur].startswith("\x1b[0m") or prefix_ansi[cur].startswith("\x1b[m")
            ):
                buf.append(entry_sgr)
        for k in range(cur, cut):
            if prefix_ansi[k]:
                buf.append(prefix_ansi[k])
            buf.append(chars[k])

        if cut == n:
            if trailing_ansi:
                buf.append(trailing_ansi)
            elif state_after_all:
                buf.append("\x1b[0m")
        else:
            if state_before_prefix[cut]:
                buf.append("\x1b[0m")
        lines.append("".join(buf))
        cur = next_cur
        first = False

    return "\n".join(lines)


def wrap_line(text: str, max_len: int | None = None, *, indent: str = "  ") -> str:
    """Wrap long console text onto indented continuation lines (ANSI-aware, zero truncation).

    Measures visible width excluding ANSI escape codes, prefers clean split points
    (` | `, `, `, `; `, ` `) before hard column wrapping, carries active SGR color codes
    across wrapped lines with clean `\\x1b[0m` boundaries, and never drops characters or appends `...`.
    """
    lim = _effective_max_width(max_len)
    raw = str(text)
    if "\n" not in raw and "\r" not in raw and len(_ANSI_RE.sub("", raw)) <= lim:
        return raw
    trailing_nl = raw.endswith("\n")
    body = raw[:-1] if trailing_nl else raw
    if body.endswith("\r"):
        body = body[:-1]
    wrapped = "\n".join(_wrap_single_line(part.rstrip("\r"), lim, indent) for part in body.split("\n"))
    return wrapped + ("\n" if trailing_nl else "")


def clip_line(text: str, max_len: int | None = None) -> str:
    """Truncate a single console line to at most `max_len` visible chars (ANSI-escape aware)."""
    lim = MAX_CONSOLE_WIDTH if max_len is None else max(16, int(max_len))
    raw = str(text)
    if "\n" not in raw and len(_ANSI_RE.sub("", raw)) <= lim:
        return raw
    # Preserve newline only if caller passed trailing newline
    trailing_nl = raw.endswith("\n")
    body = raw.rstrip("\r\n")
    if len(_ANSI_RE.sub("", body)) <= lim:
        return body + ("\n" if trailing_nl else "")
    budget = lim - 3
    out: list[str] = []
    vis = 0
    saw_ansi = False
    pos = 0
    for m in _ANSI_RE.finditer(body):
        seg = body[pos : m.start()]
        if seg:
            take = min(len(seg), budget - vis)
            if take > 0:
                out.append(seg[:take])
                vis += take
            if vis >= budget:
                break
        out.append(m.group(0))
        saw_ansi = True
        pos = m.end()
    if vis < budget and pos < len(body):
        out.append(body[pos : pos + (budget - vis)])
    clipped = "".join(out) + "..." + ("\x1b[0m" if saw_ansi else "")
    return clipped + ("\n" if trailing_nl else "")

_COLOR = {
    "dim": "2",
    "bold": "1",
    "red": "31",
    "bold_red": "1;31",
    "green": "32",
    "bold_green": "1;32",
    "yellow": "33",
    "orange_red": "1;38;5;202",
    "blue": "34",
    "bold_blue": "1;34",
    "magenta": "35",
    "bold_magenta": "1;35",
    "cyan": "36",
    "bold_cyan": "1;36",
}

# Distinct high-contrast color families for Celeris execution modes (Colab light & dark safe):
#   full      -> bold_green   (peak Full CUDA Graph acceleration)
#   piecewise -> bold_cyan    (normal Piecewise Inductor/Triton compilation)
#   eager     -> bold_magenta (degraded/fallback Eager execution — unmistakable alert tint)
GRAPH_MODE_COLOR = {
    "full": "bold_green",
    "piecewise": "bold_cyan",
    "eager": "bold_magenta",
}

_LEVELS = (("[warn]", "orange_red"), ("[WARN]", "orange_red"), ("[ok]", "green"), ("[FAIL]", "red"))


def _auto() -> bool:
    v = (os.environ.get("VR_COLOR") or "").strip().lower()
    if v:
        return v not in ("0", "false", "no", "off")
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    return True


ON = _auto()


def paint(text: str, color: str) -> str:
    return f"\x1b[0m\x1b[{_COLOR[color]}m{text}\x1b[0m" if ON else text


def graph_mode_color(mode: str | None) -> str:
    """Map Celeris graph mode (`full` / `piecewise` / `eager`) to its distinct color family."""
    key = str(mode or "").strip().lower()
    return GRAPH_MODE_COLOR.get(key, "green")


def paint_graph_mode(mode: str | None, *, text: str | None = None) -> str:
    """Paint a Celeris graph mode badge (`[FULL]` / `[PIECEWISE]` / `[EAGER]`) or custom text."""
    key = str(mode or "").strip().lower()
    label = text if text is not None else (f"[{key.upper()}]" if key else "")
    if not label:
        return ""
    return paint(label, graph_mode_color(key))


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
    return paint("[warn]", "orange_red") + " " + msg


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
