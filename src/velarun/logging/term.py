"""Semantic terminal coloring, ANSI reset sanitizer, and OOM / repeated-warning log deduplicator.

Fixes three persistent cloud/Colab console failure modes:
  1. Upstream tools (`git pull` diffstat) emit short `\x1b[m` resets that Colab's ANSI renderer
     ignores, bleeding red across all subsequent normal logs and masking real errors.
  2. PyTorch's C++ `CUDACachingAllocator.cpp` writes 3+ redundant OOM lines directly to OS `fd=2`
     during a single OOM self-healing backoff event.
  3. Libraries (`transformers`, `torch`, `datasets`) emit hundreds of identical `FutureWarning` /
     `DeprecationWarning` / `UserWarning` (+ `  warnings.warn(`) lines in tight eval loops.

Provides:
  - `normalize_ansi(text)`: rewrites bare `\x1b[m` -> `\x1b[0m` so color never bleeds.
  - Strict semantic log helpers (`info`, `ok`, `warn`, `p1`, `err`, `p0`): cyan/green/yellow/red,
    always prefixed & terminated with `\x1b[0m`; red is reserved strictly for real errors.
  - `LogSpamDeduplicator` (alias `OomLogDeduplicator`): collapses C++ OOM bursts into 1 compact
    yellow line per cooldown window AND deduplicates repeated Python warning lines (+ their
    trailing `  warnings.warn(` source lines) across the entire run, while passing all real
    errors / tracebacks untouched.
  - `install_clean_console()`: one-call activation (with POSIX `fd=2` interception + Python
    `warnings.showwarning` dedup).
"""
from __future__ import annotations

import atexit
import os
import re
import sys
import threading
import time
import warnings
from typing import Any, Callable, TextIO

from velarun.logging import runlog

_BARE_RESET_RE = re.compile(r"\x1b\[;*[m]")
_CPP_OOM_RE = re.compile(
    r"^\s*\[W\d{4}\s+[\d:.]+\s+CUDACachingAllocator\.cpp:\d+\]\s*"
    r"(expandable_segments:\s*memory mapping failed with OOM.*|.*out of memory.*)$",
    re.IGNORECASE,
)
_PY_WARN_RE = re.compile(
    r"^\s*(?P<loc>[^\s:]+\.py:\d+):\s*(?P<cat>[A-Za-z0-9_]*Warning):\s*(?P<msg>.*)$"
)
_WARN_SRC_RE = re.compile(r"^\s+warnings\.warn\(")
_BYTES_TRY_RE = re.compile(r"trying to map\s+(\d+)\s+bytes", re.IGNORECASE)
_BYTES_FREE_RE = re.compile(r"free:\s*(\d+)", re.IGNORECASE)

_LEVEL_COLOR = {
    "info": "",  # Default terminal text (black on white Colab) — keep routine logs uncluttered!
    "progress": "bold_blue",
    "ok": "green",
    "warn": "orange_red",
    "p1": "orange_red",
    "downgrade": "bold_magenta",
    "err": "bold_red",
    "p0": "bold_red",
}

_STEP_HB_LINE_RE = re.compile(
    r"^(?P<pre>.*?)(?P<tag>\[step-hb\])\s+(?P<rest>.*)$"
)
_DOWNGRADE_LINE_RE = re.compile(
    r"(auto-downgrade|falling back to MATH SDPA|downgraded?\s+\S+\s*->\s*eager|CELERIS_GRAPH_DOWNGRADED)",
    re.IGNORECASE,
)
_CELERIS_MODE_LINE_RE = re.compile(
    r"\[celeris\]\s+(?:plan\([^)]*\):\s+.*?\bgraph=|active_mode=)(full|piecewise|eager)\b",
    re.IGNORECASE,
)
_WARN_LINE_RE = re.compile(r"(\[WARN\]|\[warn\]|\[P1\]|\[ALERT\])")
_OOM_BACKOFF_LINE_RE = re.compile(
    r"(\bB\d+\s*(?:→|->)\s*B\d+\s+OOM\b|\[CB soft-preempt\])"
)
_ERROR_LINE_RE = re.compile(
    r"(\[P0\]|\[ERR\]|\[ERROR\]|Traceback \(most recent call last\):|^\s*[A-Za-z0-9_]*Error:)"
)
_HB_HIGHLIGHT_RE = re.compile(r"\b(done=\d+/\d+|eta=[0-9.]+[smh])\b")


def normalize_ansi(text: str) -> str:
    """Replace short `\x1b[m` / `\x1b[;m` SGR resets with explicit `\x1b[0m` (Colab-safe)."""
    if "\x1b[" not in text:
        return text
    return _BARE_RESET_RE.sub("\x1b[0m", text)


def format_semantic(tag: str, msg: str, *, level: str = "info") -> str:
    """Format a single semantic status line with explicit leading/trailing `\x1b[0m`.

    Routine `info` logs stay plain default color (black on white Colab); only key events
    (progress heartbeats, acceleration downgrades, warnings/P1, errors/P0, milestones) are tinted.
    """
    color = _LEVEL_COLOR.get(level, "")
    reset = "\x1b[0m" if runlog.ON else ""
    clean_msg = normalize_ansi(msg)
    if not color or not runlog.ON:
        return f"{reset}[{tag}] {clean_msg}{reset}"
    head = runlog.paint(f"[{tag}]", color)
    if level in ("err", "p0"):
        return f"{reset}{head} {runlog.paint(clean_msg, 'red')}{reset}"
    if level in ("warn", "p1"):
        return f"{reset}{head} {runlog.paint(clean_msg, 'orange_red')}{reset}"
    if level == "downgrade":
        return f"{reset}{head} {runlog.paint(clean_msg, 'magenta')}{reset}"
    return f"{reset}{head} {clean_msg}{reset}"


def format_step_heartbeat(line: str) -> str:
    """Highlight `[step-hb]` progress heartbeat in crisp blue while keeping rest clean black."""
    clean = normalize_ansi(line.rstrip("\r\n"))
    if not runlog.ON:
        return clean
    m = _STEP_HB_LINE_RE.match(clean)
    if not m:
        return f"\x1b[0m{clean}\x1b[0m"
    tag_p = runlog.paint(m.group("tag"), "bold_blue")
    rest = _HB_HIGHLIGHT_RE.sub(lambda mm: runlog.paint(mm.group(1), "bold_blue"), m.group("rest"))
    return f"\x1b[0m{m.group('pre')}{tag_p} {rest}\x1b[0m"


def style_stream_line(clean: str) -> str:
    """Apply minimal semantic highlighting to high-signal lines; routine logs remain default black."""
    if not runlog.ON:
        return clean
    if "\x1b[" in clean:
        return f"\x1b[0m{clean}\x1b[0m"
    if "[step-hb]" in clean:
        return format_step_heartbeat(clean)
    if _ERROR_LINE_RE.search(clean):
        return f"\x1b[0m{runlog.paint(clean, 'bold_red')}\x1b[0m"
    if _DOWNGRADE_LINE_RE.search(clean):
        return f"\x1b[0m{runlog.paint(clean, 'bold_magenta')}\x1b[0m"
    m_mode = _CELERIS_MODE_LINE_RE.search(clean)
    if m_mode:
        return f"\x1b[0m{runlog.paint_graph_mode(m_mode.group(1), text=clean)}\x1b[0m"
    if _WARN_LINE_RE.search(clean):
        return f"\x1b[0m{runlog.paint(clean, 'orange_red')}\x1b[0m"
    if _OOM_BACKOFF_LINE_RE.search(clean):
        return f"\x1b[0m{runlog.paint(clean, 'yellow')}\x1b[0m"
    # Routine logs: explicit `\x1b[0m` reset only -> crisp default black, zero color bleed!
    return f"\x1b[0m{clean}"


def emit(tag: str, msg: str, *, level: str = "info", stream: TextIO | None = None) -> None:
    """Emit a semantic colored log line. Only `err`/`p0` default to stderr; normal logs go to stdout."""
    out = stream if stream is not None else (sys.stderr if level in ("err", "p0") else sys.stdout)
    out.write(format_semantic(tag, msg, level=level) + "\n")
    out.flush()


def info(tag: str, msg: str) -> None:
    emit(tag, msg, level="info")


def ok(tag: str, msg: str) -> None:
    emit(tag, msg, level="ok")


def warn(tag: str, msg: str) -> None:
    emit(tag, msg, level="warn")


def p1(tag: str, msg: str) -> None:
    emit(f"P1][{tag}", msg, level="p1")


def err(tag: str, msg: str) -> None:
    emit(tag, msg, level="err")


def p0(tag: str, msg: str) -> None:
    emit(f"P0][{tag}", msg, level="p0")


def reset_console_color(stream: TextIO | None = None) -> None:
    """Emit an explicit `\x1b[0m` reset to clear any leaked upstream ANSI color (e.g. git pull)."""
    if not runlog.ON:
        return
    out = stream or sys.stdout
    try:
        out.write("\x1b[0m")
        out.flush()
    except OSError:
        pass


def _summarize_cpp_oom_line(line: str) -> str:
    m_try = _BYTES_TRY_RE.search(line)
    m_free = _BYTES_FREE_RE.search(line)
    bits: list[str] = []
    if m_try:
        bits.append(f"req={int(m_try.group(1)) / (1024 ** 2):.0f}MB")
    if m_free:
        bits.append(f"free={int(m_free.group(1)) / (1024 ** 2):.0f}MB")
    detail = f" ({', '.join(bits)})" if bits else ""
    return format_semantic("vram", f"CUDACachingAllocator OOM{detail}", level="warn")


class LogSpamDeduplicator:
    """Thread-safe line filter normalizing ANSI resets, collapsing C++ OOM bursts & repeated warnings."""

    def __init__(self, *, window_s: float = 10.0, dedup_warnings: bool = True) -> None:
        self.window_s = max(0.5, float(window_s))
        self.dedup_warnings = bool(dedup_warnings)
        self._lock = threading.Lock()
        self._last_oom_ts: float = 0.0
        self._suppressed_oom: int = 0
        self._seen_warnings: dict[tuple[str, str, str], int] = {}
        self._drop_next_warn_src: bool = False
        self.total_oom_lines: int = 0
        self.total_suppressed: int = 0
        self.total_suppressed_warnings: int = 0

    def filter_line(self, line: str, *, now: float | None = None) -> list[str]:
        """Process one line (with or without trailing newline) and return 0+ output lines."""
        ts = time.monotonic() if now is None else float(now)
        stripped = line.rstrip("\r\n")
        clean = normalize_ansi(stripped)

        # 1) PyTorch C++ CUDACachingAllocator OOM burst collapsing
        if _CPP_OOM_RE.match(clean):
            with self._lock:
                self._drop_next_warn_src = False
                self.total_oom_lines += 1
                if self._last_oom_ts > 0.0 and (ts - self._last_oom_ts) < self.window_s:
                    self._suppressed_oom += 1
                    self.total_suppressed += 1
                    return []
                out: list[str] = []
                if self._suppressed_oom >= 5:
                    out.append(
                        format_semantic(
                            "vram",
                            f"collapsed {self._suppressed_oom} repeat allocator OOM lines",
                            level="warn",
                        )
                        + "\n"
                    )
                self._suppressed_oom = 0
                self._last_oom_ts = ts
                out.append(_summarize_cpp_oom_line(clean) + "\n")
                return out

        # 2) Repeated Python library warnings (`file.py:129: FutureWarning: ...` + `  warnings.warn(`)
        if self.dedup_warnings:
            m_warn = _PY_WARN_RE.match(clean)
            if m_warn:
                key = (m_warn.group("loc"), m_warn.group("cat"), m_warn.group("msg")[:160])
                with self._lock:
                    cnt = self._seen_warnings.get(key, 0) + 1
                    self._seen_warnings[key] = cnt
                    # Always suppress the noisy trailing `  warnings.warn(` line (even on first sight)
                    self._drop_next_warn_src = True
                    if cnt > 1:
                        self.total_suppressed_warnings += 1
                        self.total_suppressed += 1
                        return []
                short_loc = os.path.basename(m_warn.group("loc"))
                return [
                    format_semantic(
                        m_warn.group("cat"),
                        f"{short_loc}: {m_warn.group('msg')} (further repeats muted)",
                        level="warn",
                    )
                    + "\n"
                ]
            if _WARN_SRC_RE.match(clean):
                with self._lock:
                    if self._drop_next_warn_src:
                        self._drop_next_warn_src = False
                        self.total_suppressed_warnings += 1
                        self.total_suppressed += 1
                        return []

        out_lines: list[str] = []
        with self._lock:
            self._drop_next_warn_src = False
            if self._suppressed_oom >= 5 and (ts - self._last_oom_ts) >= self.window_s:
                out_lines.append(
                    format_semantic(
                        "vram",
                        f"collapsed {self._suppressed_oom} repeat allocator OOM lines",
                        level="warn",
                    )
                    + "\n"
                )
                self._suppressed_oom = 0
        suffix = "\n" if line.endswith("\n") else ""
        out_lines.append(style_stream_line(clean) + suffix)
        return out_lines


# Backwards-compatible alias
OomLogDeduplicator = LogSpamDeduplicator


class _FilteredStream:
    """Line-buffered TextIO wrapper applying `LogSpamDeduplicator` to Python writes."""

    def __init__(self, wrapped: TextIO, dedup: LogSpamDeduplicator) -> None:
        self._wrapped = wrapped
        self._dedup = dedup
        self._buf = ""
        self._lock = threading.Lock()

    def write(self, s: str) -> int:
        if not s:
            return 0
        with self._lock:
            self._buf += s
            while "\n" in self._buf:
                ln, self._buf = self._buf.split("\n", 1)
                for out_ln in self._dedup.filter_line(ln + "\n"):
                    self._wrapped.write(out_ln)
            self._wrapped.flush()
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if self._buf:
                for out_ln in self._dedup.filter_line(self._buf):
                    self._wrapped.write(out_ln)
                self._buf = ""
            self._wrapped.flush()

    def isatty(self) -> bool:
        try:
            return bool(self._wrapped.isatty())
        except Exception:
            return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class CleanConsoleHandle:
    """Active console filter handle; call `.restore()` (or use as context manager) to uninstall."""

    def __init__(
        self,
        *,
        dedup: LogSpamDeduplicator,
        orig_stderr: TextIO | None = None,
        orig_showwarning: Callable[..., Any] | None = None,
        dedup_showwarning: Callable[..., Any] | None = None,
        fd2_orig: int | None = None,
        fd2_pipe_r: int | None = None,
        fd2_thread: threading.Thread | None = None,
    ) -> None:
        self.dedup = dedup
        self._orig_stderr = orig_stderr
        self._orig_showwarning = orig_showwarning
        self._dedup_showwarning = dedup_showwarning
        self._fd2_orig = fd2_orig
        self._fd2_pipe_r = fd2_pipe_r
        self._fd2_thread = fd2_thread
        self._restored = False

    def restore(self) -> None:
        global _GLOBAL_HANDLE
        if self._restored:
            return
        self._restored = True
        if _GLOBAL_HANDLE is self:
            _GLOBAL_HANDLE = None
        try:
            if self._orig_showwarning is not None:
                if self._dedup_showwarning is None or warnings.showwarning is self._dedup_showwarning:
                    warnings.showwarning = self._orig_showwarning
                self._orig_showwarning = None
            if self._fd2_orig is not None:
                try:
                    sys.stderr.flush()
                except Exception:
                    pass
                os.dup2(self._fd2_orig, 2)
                os.close(self._fd2_orig)
                self._fd2_orig = None
                if self._fd2_thread is not None and self._fd2_thread.is_alive():
                    self._fd2_thread.join(timeout=1.0)
            if self._orig_stderr is not None and isinstance(sys.stderr, _FilteredStream):
                try:
                    sys.stderr.flush()
                except Exception:
                    pass
                sys.stderr = self._orig_stderr
        except Exception:
            pass

    def __enter__(self) -> "CleanConsoleHandle":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.restore()


_GLOBAL_HANDLE: CleanConsoleHandle | None = None


def install_clean_console(
    *,
    dedup_cpp_oom: bool = True,
    dedup_warnings: bool = True,
    dedup_window_s: float = 10.0,
    capture_fd2: bool = True,
) -> CleanConsoleHandle:
    """Install ANSI color-bleed sanitizer + C++ OOM burst & Python warning spam deduplicators.

    Idempotent: repeated calls return the existing active handle.
    """
    global _GLOBAL_HANDLE
    reset_console_color()
    if _GLOBAL_HANDLE is not None and not _GLOBAL_HANDLE._restored:
        if (
            dedup_warnings
            and _GLOBAL_HANDLE._dedup_showwarning is not None
            and warnings.showwarning is not _GLOBAL_HANDLE._dedup_showwarning
        ):
            # Re-arm warning deduplicator if a third-party context (e.g. pytest,
            # logging.captureWarnings, or notebooks) overwrote warnings.showwarning.
            _GLOBAL_HANDLE._orig_showwarning = warnings.showwarning
            warnings.showwarning = _GLOBAL_HANDLE._dedup_showwarning
        return _GLOBAL_HANDLE

    dedup = LogSpamDeduplicator(window_s=dedup_window_s, dedup_warnings=dedup_warnings)

    orig_showwarning: Callable[..., Any] | None = None
    dedup_showwarning: Callable[..., Any] | None = None
    if dedup_warnings:
        orig_showwarning = warnings.showwarning
        seen_py_warns: set[tuple[str, int, str, str]] = set()
        warn_lock = threading.Lock()

        def _dedup_showwarning(
            message: Any,
            category: Any,
            filename: str,
            lineno: int,
            file: Any = None,
            line: Any = None,
        ) -> None:
            cat_name = getattr(category, "__name__", str(category))
            msg_str = str(message)
            key = (str(filename), int(lineno), cat_name, msg_str[:160])
            with warn_lock:
                if key in seen_py_warns:
                    dedup.total_suppressed_warnings += 1
                    dedup.total_suppressed += 1
                    return
                seen_py_warns.add(key)
            out_stream = file if file is not None else sys.stdout
            short_loc = f"{os.path.basename(str(filename))}:{int(lineno)}"
            try:
                out_stream.write(
                    format_semantic(
                        cat_name,
                        f"{short_loc}: {msg_str} (further repeats muted)",
                        level="warn",
                    )
                    + "\n"
                )
                out_stream.flush()
            except OSError:
                pass

        dedup_showwarning = _dedup_showwarning
        warnings.showwarning = _dedup_showwarning

    if not dedup_cpp_oom and not dedup_warnings:
        h = CleanConsoleHandle(dedup=dedup, orig_showwarning=orig_showwarning, dedup_showwarning=dedup_showwarning)
        _GLOBAL_HANDLE = h
        return h

    # On POSIX, capture native fd=2 so C++ `CUDACachingAllocator.cpp` writes are intercepted!
    if capture_fd2 and os.name != "nt" and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            sys.stderr.flush()
            orig_fd2 = os.dup(2)
            r_fd, w_fd = os.pipe()
            os.dup2(w_fd, 2)
            os.close(w_fd)

            def _pump_fd2() -> None:
                try:
                    with os.fdopen(r_fd, "r", encoding="utf-8", errors="replace", buffering=1) as reader:
                        for raw_ln in reader:
                            for out_ln in dedup.filter_line(raw_ln):
                                # Route collapsed allocator OOM & deduped warnings to stdout so Colab
                                # does NOT wrap them in red stderr boxes; keep real errors on fd2.
                                is_non_err = ("[vram]" in out_ln) or ("(further repeats muted)" in out_ln)
                                data = out_ln.encode("utf-8", errors="replace")
                                target_fd = 1 if is_non_err else orig_fd2
                                try:
                                    os.write(target_fd, data)
                                except OSError:
                                    pass
                except Exception:
                    pass

            th = threading.Thread(target=_pump_fd2, name="vr-fd2-filter", daemon=True)
            th.start()
            h = CleanConsoleHandle(
                dedup=dedup,
                orig_showwarning=orig_showwarning,
                dedup_showwarning=dedup_showwarning,
                fd2_orig=orig_fd2,
                fd2_pipe_r=r_fd,
                fd2_thread=th,
            )
            _GLOBAL_HANDLE = h
            atexit.register(h.restore)
            return h
        except OSError:
            pass

    orig_err = sys.stderr
    sys.stderr = _FilteredStream(orig_err, dedup)  # type: ignore[assignment]
    h = CleanConsoleHandle(
        dedup=dedup,
        orig_stderr=orig_err,
        orig_showwarning=orig_showwarning,
        dedup_showwarning=dedup_showwarning,
    )
    _GLOBAL_HANDLE = h
    atexit.register(h.restore)
    return h
