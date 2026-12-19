#!/usr/bin/env python3
"""Static anti-bypass linter (`vr-lint`) enforcing Celeris + VelaRun best practices.

Prevents accidental or lazy shortcuts (hand-written static batch loops, raw `model.generate`,
unjustified `perf_mode="eager"` downgrades, or silently disabling item-level resume / partial
heartbeat without explicit user approval).

Usage:
    vr-lint [paths...] [--strict]
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence

from velarun.logging import term

_ALLOW_CELERIS_RE = re.compile(r"#\s*celeris-allow\s*:\s*(\S.+)")
_ALLOW_NO_RESUME_RE = re.compile(r"#\s*user-approved-no-resume\s*:\s*(\S.+)")

_MODEL_OBJ_NAMES = frozenset({
    "model", "llm", "vlm", "base_model", "hf_model", "causal_lm", "net", "m",
})
_EVAL_FILENAME_TOKENS = ("eval", "bench", "probe", "infer", "run_")
_RESUME_MARKERS = (
    "run_resumable_eval",
    "load_partial_records",
    "append_partial_records",
    "ResumableLog",
    "partial_path_for",
)
_INFER_MARKERS = (
    "Celeris",
    "InferenceEngine",
    "ContinuousBatchDecoder",
    ".generate(",
)
_JSON_WRITE_MARKERS = (
    "atomic_write_json",
    "json.dump(",
    "json.dumps(",
)
_SKIP_DIRS = frozenset({
    ".git", ".venv", "venv", "__pycache__", "build", "dist", "node_modules", ".pytest_cache",
})


@dataclass(frozen=True)
class LintFinding:
    path: str
    lineno: int
    priority: str  # "P0" | "P1"
    code: str
    message: str


def _has_pragma(lines: list[str], lineno: int, pattern: re.Pattern[str], *, whole_file: bool = False) -> bool:
    if whole_file:
        return any(pattern.search(ln) for ln in lines)
    for idx in (lineno - 1, lineno - 2):
        if 0 <= idx < len(lines) and pattern.search(lines[idx]):
            return True
    return False


def _const_val(node: ast.AST) -> tuple[bool, object]:
    if isinstance(node, ast.Constant):
        return True, node.value
    return False, None


def _root_attr_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_len_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len"


def _is_test_path(path: Path) -> bool:
    parts = {p.lower() for p in path.parts}
    name = path.name.lower()
    return ("tests" in parts) or ("test" in parts) or name.startswith("test_") or name.endswith("_test.py")


def lint_source(source: str, *, path: str = "<string>") -> list[LintFinding]:
    """Run AST + pragma anti-bypass lint checks on Python source code."""
    findings: list[LintFinding] = []
    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        findings.append(
            LintFinding(path=path, lineno=exc.lineno or 1, priority="P0", code="SYNTAX_ERROR", message=str(exc))
        )
        return findings

    uses_inference = any(tok in source for tok in _INFER_MARKERS)
    uses_dynamic_batcher = any(
        tok in source for tok in ("TokenBudgetBatcher", "ContinuousBatchDecoder", "EvalBatchClient", "Celeris(", "InferenceEngine(")
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            ln = getattr(node, "lineno", 1)
            # 1) Raw HF `model.generate(...)` bypassing Celeris
            if isinstance(node.func, ast.Attribute) and node.func.attr == "generate":
                owner = _root_attr_name(node.func.value).lower()
                if owner in _MODEL_OBJ_NAMES and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P0",
                            code="BYPASS_CELERIS_GENERATE",
                            message=(
                                f"Raw `{owner}.generate(...)` bypasses Celeris continuous batching; "
                                "use `Celeris` / `ContinuousBatchDecoder` or annotate `# celeris-allow: <reason>`."
                            ),
                        )
                    )

            # 2) Unjustified Celeris downgrades & unauthorized resume/heartbeat disabling
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                ok_c, val = _const_val(kw.value)
                if not ok_c:
                    continue
                kln = getattr(kw, "lineno", ln)

                if (
                    (kw.arg == "perf_mode" and val == "eager")
                    or (kw.arg in ("forbid_math_sdpa", "auto_token_budget", "use_paged_cache") and val is False)
                ):
                    if not _has_pragma(lines, kln, _ALLOW_CELERIS_RE):
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=kln,
                                priority="P0",
                                code="UNJUSTIFIED_DOWNGRADE",
                                message=(
                                    f"Hardcoded downgrade `{kw.arg}={val!r}` without `# celeris-allow: <reason>` justification."
                                ),
                            )
                        )

                if (
                    (kw.arg in ("item_resume", "partial_heartbeat") and val is False)
                    or (kw.arg == "no_resume" and val is True)
                ):
                    if not _has_pragma(lines, kln, _ALLOW_NO_RESUME_RE):
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=kln,
                                priority="P0",
                                code="UNAUTHORIZED_RESUME_DISABLE",
                                message=(
                                    f"Disabling resume/heartbeat (`{kw.arg}={val!r}`) requires explicit user approval "
                                    "comment `# user-approved-no-resume: <reason>`."
                                ),
                            )
                        )

        # 3) Hand-written fixed-step static batch loop `for i in range(0, len(xs), bs):` in inference files
        if isinstance(node, ast.For) and uses_inference and not uses_dynamic_batcher:
            it = node.iter
            if (
                isinstance(it, ast.Call)
                and isinstance(it.func, ast.Name)
                and it.func.id == "range"
                and len(it.args) == 3
                and _is_len_call(it.args[1])
            ):
                ln = getattr(node, "lineno", 1)
                if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P1",
                            code="STATIC_BATCH_LOOP",
                            message=(
                                "Hand-written fixed-step `range(0, len(...), bs)` static batch loop; "
                                "use `Celeris` / `TokenBudgetBatcher` / `EvalBatchClient` or annotate `# celeris-allow: <reason>`."
                            ),
                        )
                    )

    # 4) Eval/bench script writing JSON results without item-level resume
    fname = Path(path).name.lower()
    is_eval_script = any(tok in fname for tok in _EVAL_FILENAME_TOKENS)
    writes_json = any(tok in source for tok in _JSON_WRITE_MARKERS)
    has_resume = any(tok in source for tok in _RESUME_MARKERS)
    if (
        is_eval_script
        and uses_inference
        and writes_json
        and not has_resume
        and not _has_pragma(lines, 1, _ALLOW_NO_RESUME_RE, whole_file=True)
    ):
        findings.append(
            LintFinding(
                path=path,
                lineno=1,
                priority="P1",
                code="MISSING_ITEM_RESUME",
                message=(
                    "Eval script writes JSON without item-level partial resume (`run_resumable_eval` / "
                    "`load_partial_records` / `ResumableLog`); wrap with `run_resumable_eval` or add "
                    "`# user-approved-no-resume: <reason>`."
                ),
            )
        )

    return findings


def iter_python_files(paths: Sequence[str | os.PathLike[str]], *, include_tests: bool = False) -> Iterable[Path]:
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            if p.suffix == ".py" and (include_tests or not _is_test_path(p)):
                yield p
            continue
        if p.is_dir():
            for root, dirs, files in os.walk(p):
                dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS and (include_tests or d.lower() != "tests")]
                for fn in sorted(files):
                    if not fn.endswith(".py"):
                        continue
                    fp = Path(root) / fn
                    if include_tests or not _is_test_path(fp):
                        yield fp


def lint_paths(
    paths: Sequence[str | os.PathLike[str]],
    *,
    include_tests: bool = False,
) -> list[LintFinding]:
    all_findings: list[LintFinding] = []
    for fp in iter_python_files(paths, include_tests=include_tests):
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        all_findings.extend(lint_source(src, path=str(fp)))
    return all_findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VelaRun + Celeris static anti-bypass linter (`vr-lint`).")
    ap.add_argument("paths", nargs="*", default=["."], help="Files or directories to lint (default: .)")
    ap.add_argument("--strict", action="store_true", help="Fail with exit code 1 on P1 warnings as well as P0 errors")
    ap.add_argument("--include-tests", action="store_true", help="Also lint test files")
    args = ap.parse_args(argv)

    findings = lint_paths(args.paths, include_tests=args.include_tests)
    n_p0 = sum(1 for f in findings if f.priority == "P0")
    n_p1 = sum(1 for f in findings if f.priority == "P1")

    for f in findings:
        msg = f"{f.path}:{f.lineno} [{f.code}] {f.message}"
        if f.priority == "P0":
            term.p0("vr-lint", msg)
        else:
            term.p1("vr-lint", msg)

    if not findings:
        term.ok("vr-lint", "CLEAN (0 P0, 0 P1)")
        return 0
    if n_p0 > 0 or (args.strict and n_p1 > 0):
        term.err("vr-lint", f"FAILED ({n_p0} P0, {n_p1} P1)")
        return 1
    term.warn("vr-lint", f"PASS with warnings ({n_p0} P0, {n_p1} P1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
