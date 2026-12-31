"""Glass-box BypassAudit scanner and Dark Cockpit risk-tiered console formatter."""
from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Sequence

from velarun.lint.ast_utils import _call_name
from velarun.lint.config import (
    BypassAuditEntry,
    _ALLOW_CELERIS_RE,
    _ALLOW_FILE_RE,
    _ALLOW_NO_RESUME_RE,
    _HIGH_RISK_BYPASS_RE,
    _LOW_RISK_PRAGMA_RE,
    _LOW_RISK_STMT_RE,
)


def _classify_bypass_risk(kind: str, detail: str, snippet: str) -> str:
    """Classify a bypass audit entry as `'high'` (always shown) or `'low'` (folded by default).

    Fail-closed toward visibility: `engine_override`, `pragma_file`, `pragma_no_resume`, and any
    pragma whose reason or code touches GPU/engine/inference/batch/attention/cache keywords are
    ALWAYS `'high'`. Only benign CPU/IO/cache-hygiene inline pragmas are folded as `'low'`.
    """
    if kind != "pragma_inline":
        return "high"
    code_part = snippet.split("#", 1)[0]
    if _HIGH_RISK_BYPASS_RE.search(detail) or _HIGH_RISK_BYPASS_RE.search(code_part):
        return "high"
    if _LOW_RISK_PRAGMA_RE.search(detail):
        return "low"
    if _LOW_RISK_STMT_RE.match(code_part):
        return "low"
    return "high"


def scan_bypass_audit_source(source: str, *, path: str = "<string>") -> list[BypassAuditEntry]:
    """Scan a single `.py`/`.sh` file for ALL explicit bypass pragmas & `EngineOverride(...)` calls."""
    entries: list[BypassAuditEntry] = []
    lines = source.splitlines()
    for idx, ln in enumerate(lines, start=1):
        m_file = _ALLOW_FILE_RE.search(ln)
        if m_file:
            codes_s = (m_file.group(1) or "ALL").strip()
            reason_s = (m_file.group(2) or "").strip()
            det = f"[{codes_s}] {reason_s}"
            snip = ln.strip()[:120]
            entries.append(
                BypassAuditEntry(
                    path=path,
                    lineno=idx,
                    kind="pragma_file",
                    detail=det,
                    snippet=snip,
                    risk=_classify_bypass_risk("pragma_file", det, snip),
                )
            )
            continue
        m_inline = _ALLOW_CELERIS_RE.search(ln)
        if m_inline:
            det = (m_inline.group(1) or "").strip()
            snip = ln.strip()[:120]
            entries.append(
                BypassAuditEntry(
                    path=path,
                    lineno=idx,
                    kind="pragma_inline",
                    detail=det,
                    snippet=snip,
                    risk=_classify_bypass_risk("pragma_inline", det, snip),
                )
            )
            continue
        m_nores = _ALLOW_NO_RESUME_RE.search(ln)
        if m_nores:
            det = (m_nores.group(1) or "").strip()
            snip = ln.strip()[:120]
            entries.append(
                BypassAuditEntry(
                    path=path,
                    lineno=idx,
                    kind="pragma_no_resume",
                    detail=det,
                    snippet=snip,
                    risk=_classify_bypass_risk("pragma_no_resume", det, snip),
                )
            )

    if path.lower().endswith(".sh"):
        return entries

    try:
        import warnings as _warn

        with _warn.catch_warnings():
            _warn.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source, filename=path)
    except SyntaxError:
        return entries

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _call_name(node) != "EngineOverride":
            continue
        ln_no = int(getattr(node, "lineno", 1))
        parts: list[str] = []
        for a in node.args:
            try:
                parts.append(ast.unparse(a))
            except Exception:
                parts.append("...")
        for kw in node.keywords:
            if kw.arg is None:
                parts.append("**kwargs")
            else:
                try:
                    parts.append(f"{kw.arg}={ast.unparse(kw.value)}")
                except Exception:
                    parts.append(f"{kw.arg}=...")
        detail = ", ".join(parts) if parts else "(empty)"
        if len(detail) > 140:
            detail = detail[:137] + "..."
        snip = lines[ln_no - 1].strip()[:120] if 1 <= ln_no <= len(lines) else ""
        entries.append(
            BypassAuditEntry(
                path=path,
                lineno=ln_no,
                kind="engine_override",
                detail=detail,
                snippet=snip,
                risk="high",
            )
        )
    entries.sort(key=lambda e: (0 if e.risk != "low" else 1, e.lineno, e.kind))
    return entries


def scan_bypass_audit(
    paths: Sequence[str | os.PathLike[str]],
    *,
    include_tests: bool = False,
) -> list[BypassAuditEntry]:
    """Scan all `.py`/`.sh` files under `paths` for glass-box audited bypasses & `EngineOverride`s."""
    from velarun.lint.runner import iter_lint_files

    out: list[BypassAuditEntry] = []
    for fp in iter_lint_files(paths, include_tests=include_tests):
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out.extend(scan_bypass_audit_source(src, path=str(fp)))
    return out


def format_bypass_audit_lines(
    entries: Sequence[BypassAuditEntry],
    *,
    root: Path | None = None,
    max_items: int = 20,
    prefix: str = "[BypassAudit]",
    project_name: str = "",
    show_low_risk: bool = False,
) -> list[str]:
    """Format glass-box bypass audit entries under the Dark Cockpit Principle (ZERO disk files).

    High-risk GPU/engine/inference overrides are ALWAYS listed first and never buried behind
    benign CPU/IO/cache-hygiene pragmas, which fold into a single count unless `show_low_risk=True`.
    """
    scope_s = f" in {project_name}" if project_name else ""
    if not entries:
        return [f"{prefix} 0 bypasses / overrides{scope_s} (100% default engine path)"]

    high = [e for e in entries if e.risk != "low"]
    low = [e for e in entries if e.risk == "low"]

    if not high and not show_low_risk:
        return [f"{prefix} 0 GPU/engine overrides{scope_s} ({len(low)} low-risk cpu/io pragmas folded)"]

    if show_low_risk:
        ordered = high + low
        n_files = len({e.path for e in ordered})
        header = (
            f"{prefix} {len(ordered)} explicit bypass/override(s){scope_s} across {n_files} file(s) "
            f"({len(high)} high-risk, {len(low)} low-risk):"
        )
    else:
        ordered = high
        n_files = len({e.path for e in high})
        low_note = f"; {len(low)} low-risk cpu/io pragmas folded" if low else ""
        header = f"{prefix} {len(high)} GPU/engine override(s){scope_s} across {n_files} file(s){low_note}:"

    out_lines = [header]
    shown = ordered[:max_items]
    for e in shown:
        disp_path = e.path
        if root is not None:
            try:
                disp_path = str(Path(e.path).resolve().relative_to(root.resolve())).replace("\\", "/")
            except Exception:
                disp_path = Path(e.path).name
        det = e.detail.replace("\n", " ").strip()
        if len(det) > 100:
            det = det[:97] + "..."
        risk_tag = "" if not show_low_risk else f"/{e.risk}"
        out_lines.append(f"  - {disp_path}:{e.lineno} [{e.kind}{risk_tag}] {det}")
    if len(ordered) > len(shown):
        more_lbl = "audited bypass/override(s)" if show_low_risk else "high-risk override(s)"
        out_lines.append(f"  ... (+{len(ordered) - len(shown)} more {more_lbl})")
    return out_lines
