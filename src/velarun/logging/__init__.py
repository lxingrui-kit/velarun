"""Console formatting, semantic coloring, OOM/warning dedup, and live event markers."""

from velarun.logging import livelog, runlog, term
from velarun.logging.term import (
    CleanConsoleHandle,
    LogSpamDeduplicator,
    OomLogDeduplicator,
    install_clean_console,
    normalize_ansi,
    reset_console_color,
)

__all__ = [
    "CleanConsoleHandle",
    "LogSpamDeduplicator",
    "OomLogDeduplicator",
    "install_clean_console",
    "livelog",
    "normalize_ansi",
    "reset_console_color",
    "runlog",
    "term",
]
