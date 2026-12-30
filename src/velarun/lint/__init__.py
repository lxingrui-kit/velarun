"""Strict static anti-bypass & hygiene linter package (`vr-lint` / `python -m velarun.lint`)."""
from __future__ import annotations

from velarun.lint.audit import (
    format_bypass_audit_lines,
    scan_bypass_audit,
    scan_bypass_audit_source,
)
from velarun.lint.config import (
    A_CLASS_ZERO_EXCEPTION_RULES,
    LINT_CONFIG,
    BypassAuditEntry,
    LintFinding,
)
from velarun.lint.rules_engine import lint_shell_source
from velarun.lint.runner import iter_lint_files, lint_paths, lint_source, main

__all__ = [
    "A_CLASS_ZERO_EXCEPTION_RULES",
    "BypassAuditEntry",
    "LINT_CONFIG",
    "LintFinding",
    "format_bypass_audit_lines",
    "iter_lint_files",
    "lint_paths",
    "lint_shell_source",
    "lint_source",
    "main",
    "scan_bypass_audit",
    "scan_bypass_audit_source",
]
