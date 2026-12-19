"""Console formatting, semantic coloring, OOM/warning dedup, and live event markers."""

from velarun.logging import livelog, runlog, term
from velarun.logging.term import (
    CleanConsoleHandle,
    LogSpamDeduplicator,
    OomLogDeduplicator,
    format_step_heartbeat,
    install_clean_console,
    normalize_ansi,
    reset_console_color,
    style_stream_line,
)

__all__ = [
    "CleanConsoleHandle",
    "LogSpamDeduplicator",
    "OomLogDeduplicator",
    "format_step_heartbeat",
    "install_clean_console",
    "livelog",
    "normalize_ansi",
    "reset_console_color",
    "runlog",
    "style_stream_line",
    "term",
]
