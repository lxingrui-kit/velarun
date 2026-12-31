"""Linter orchestrator (`lint_source`, `lint_paths`, `iter_lint_files`, and `vr-lint` CLI)."""
from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
from typing import Iterable, Sequence

from velarun.lint.ast_utils import (
    _analyze_module_cpu_provenance,
    _collect_scope_celeris_vars,
    _collect_scope_consts,
    _collect_scope_cpu_vars,
    _collect_scope_len_vars,
    _func_param_names,
    _is_test_path,
    _iter_scope_stmts,
    build_lint_context,
)
from velarun.lint.audit import format_bypass_audit_lines, scan_bypass_audit
from velarun.lint.config import LintFinding, _SKIP_DIRS
from velarun.lint.rules_engine import check_engine_module, check_engine_node, lint_shell_source
from velarun.lint.rules_hygiene import (
    check_hygiene_module,
    check_hygiene_node,
    check_unclosed_celeris_in_scope,
    check_zero_trust_anti_bugs_in_scope,
)
from velarun.logging import term


def lint_source(source: str, *, path: str = "<string>") -> list[LintFinding]:
    """Run strict AST + pragma anti-bypass & hygiene lint checks on Python or shell source code."""
    p_obj = Path(path)
    if p_obj.suffix.lower() == ".sh":
        return lint_shell_source(source, path=path)

    findings: list[LintFinding] = []
    try:
        import warnings as _warn

        with _warn.catch_warnings():
            _warn.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        findings.append(
            LintFinding(path=path, lineno=exc.lineno or 1, priority="P0", code="SYNTAX_ERROR", message=str(exc))
        )
        return findings

    ctx = build_lint_context(source, tree, path=path)
    need_cpu_prov = ctx.has_cusolver_attr and (not ctx.is_internal) and (not ctx.is_test)
    cpu_returning_fns, fn_cpu_params = _analyze_module_cpu_provenance(tree) if need_cpu_prov else ({}, {})

    def _visit_node(
        node: ast.AST,
        env: dict[str, object],
        scope_celeris_vars: set[str],
        scope_len_vars: set[str],
        scope_cpu_vars: set[str],
        in_loop: bool = False,
        loop_ln: int = 0,
        loop_depth: int = 0,
        _skip_zt_check: bool = False,
    ) -> None:
        oom_try_flagged = check_engine_node(
            ctx,
            node,
            env=env,
            scope_celeris_vars=scope_celeris_vars,
            scope_len_vars=scope_len_vars,
            in_loop=in_loop,
            loop_ln=loop_ln,
            findings=findings,
        )
        check_hygiene_node(
            ctx,
            node,
            env=env,
            scope_celeris_vars=scope_celeris_vars,
            scope_cpu_vars=scope_cpu_vars,
            in_loop=in_loop,
            loop_ln=loop_ln,
            loop_depth=loop_depth,
            oom_try_flagged=oom_try_flagged,
            findings=findings,
        )

        if isinstance(node, ast.ClassDef):
            cls_tokens: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    cls_tokens.add(sub.id)
                elif isinstance(sub, ast.Attribute):
                    cls_tokens.add(sub.attr)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and not ctx.is_internal and not ctx.is_test:
                    check_zero_trust_anti_bugs_in_scope(
                        child.body,
                        imported_names=ctx.imported_names,
                        lines=ctx.lines,
                        path=ctx.path,
                        findings=findings,
                        enclosing_names=cls_tokens,
                    )
                _visit_node(
                    child,
                    env,
                    scope_celeris_vars,
                    scope_len_vars,
                    scope_cpu_vars,
                    in_loop=False,
                    loop_ln=0,
                    _skip_zt_check=isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)),
                )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pnames = _func_param_names(node)
            fn_stmts = list(_iter_scope_stmts(node.body))
            child_env = _collect_scope_consts(node.body, env)
            child_celeris = _collect_scope_celeris_vars(node.body, scope_celeris_vars, pnames, scope_stmts=fn_stmts)
            child_len = _collect_scope_len_vars(node.body, scope_len_vars, pnames, scope_stmts=fn_stmts)
            if need_cpu_prov:
                seeded_cpu = (set(scope_cpu_vars) - set(pnames)) | fn_cpu_params.get(node.name, set())
                child_cpu = _collect_scope_cpu_vars(node.body, seeded_cpu, cpu_returning_fns, (), scope_stmts=fn_stmts)
            else:
                child_cpu = scope_cpu_vars
            if not ctx.is_internal and not ctx.is_test:
                if ctx.has_celeris_ctor:
                    check_unclosed_celeris_in_scope(
                        node.body, lines=ctx.lines, path=ctx.path, findings=findings, scope_stmts=fn_stmts
                    )
                if not _skip_zt_check:
                    check_zero_trust_anti_bugs_in_scope(
                        node.body,
                        imported_names=ctx.imported_names,
                        lines=ctx.lines,
                        path=ctx.path,
                        findings=findings,
                        scope_stmts=fn_stmts,
                    )
            for child in ast.iter_child_nodes(node):
                _visit_node(child, child_env, child_celeris, child_len, child_cpu, in_loop=False, loop_ln=0, loop_depth=0)
        elif isinstance(node, (ast.For, ast.While)):
            cur_loop_ln = getattr(node, "lineno", loop_ln)
            for child in ast.iter_child_nodes(node):
                _visit_node(
                    child,
                    env,
                    scope_celeris_vars,
                    scope_len_vars,
                    scope_cpu_vars,
                    in_loop=True,
                    loop_ln=cur_loop_ln,
                    loop_depth=loop_depth + 1,
                )
        else:
            for child in ast.iter_child_nodes(node):
                _visit_node(
                    child,
                    env,
                    scope_celeris_vars,
                    scope_len_vars,
                    scope_cpu_vars,
                    in_loop=in_loop,
                    loop_ln=loop_ln,
                    loop_depth=loop_depth,
                )

    mod_stmts = list(_iter_scope_stmts(tree.body))
    mod_env = _collect_scope_consts(tree.body)
    mod_celeris = _collect_scope_celeris_vars(tree.body, scope_stmts=mod_stmts)
    mod_len = _collect_scope_len_vars(tree.body, scope_stmts=mod_stmts)
    mod_cpu = _collect_scope_cpu_vars(tree.body, set(), cpu_returning_fns, scope_stmts=mod_stmts) if need_cpu_prov else set()
    if not ctx.is_internal and not ctx.is_test:
        if ctx.has_celeris_ctor:
            check_unclosed_celeris_in_scope(
                tree.body, lines=ctx.lines, path=ctx.path, findings=findings, scope_stmts=mod_stmts
            )
        check_zero_trust_anti_bugs_in_scope(
            tree.body,
            imported_names=ctx.imported_names,
            lines=ctx.lines,
            path=ctx.path,
            findings=findings,
            scope_stmts=mod_stmts,
        )
    for stmt in tree.body:
        _visit_node(stmt, mod_env, mod_celeris, mod_len, mod_cpu, in_loop=False, loop_ln=0)

    check_engine_module(ctx, findings)
    check_hygiene_module(ctx, findings)
    return findings


def iter_lint_files(paths: Sequence[str | os.PathLike[str]], *, include_tests: bool = False) -> Iterable[Path]:
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            if p.suffix.lower() in (".py", ".sh") and (include_tests or not _is_test_path(p)):
                yield p
            continue
        if p.is_dir():
            for root, dirs, files in os.walk(p):
                dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_DIRS and (include_tests or d.lower() != "tests")]
                for fn in sorted(files):
                    if not (fn.endswith(".py") or fn.endswith(".sh")):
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
    for fp in iter_lint_files(paths, include_tests=include_tests):
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        all_findings.extend(lint_source(src, path=str(fp)))
    return all_findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VelaRun + Celeris strict static anti-bypass linter (`vr-lint`).")
    ap.add_argument("paths", nargs="*", default=["."], help="Files or directories to lint (default: .)")
    ap.add_argument("--strict", action="store_true", help="Fail with exit code 1 on P1 warnings as well as P0 errors")
    ap.add_argument("--include-tests", action="store_true", help="Also lint test files")
    ap.add_argument(
        "--all-bypasses",
        action="store_true",
        help="Also list folded low-risk cpu/io pragmas in BypassAudit output",
    )
    args = ap.parse_args(argv)

    findings = lint_paths(args.paths, include_tests=args.include_tests)
    bypasses = scan_bypass_audit(args.paths, include_tests=args.include_tests)
    n_p0 = sum(1 for f in findings if f.priority == "P0")
    n_p1 = sum(1 for f in findings if f.priority == "P1")
    high_bp = [b for b in bypasses if b.risk != "low"]
    low_bp = [b for b in bypasses if b.risk == "low"]

    for f in findings:
        msg = f"{f.path}:{f.lineno} [{f.code}] {f.message}"
        if f.priority == "P0":
            term.p0("vr-lint", msg)
        else:
            term.p1("vr-lint", msg)

    if high_bp or (args.all_bypasses and bypasses):
        for line in format_bypass_audit_lines(
            bypasses,
            prefix="[BYPASS AUDIT]",
            show_low_risk=bool(args.all_bypasses),
        ):
            term.warn("vr-lint", line)

    if not findings:
        if high_bp:
            fold_s = f", {len(low_bp)} low-risk folded" if (low_bp and not args.all_bypasses) else ""
            term.ok("vr-lint", f"CLEAN (0 P0, 0 P1; {len(high_bp)} GPU/engine override(s) shown above{fold_s})")
        elif low_bp:
            term.ok("vr-lint", f"CLEAN (0 P0, 0 P1; 0 GPU/engine overrides, {len(low_bp)} low-risk cpu/io pragmas folded)")
        else:
            term.ok("vr-lint", "CLEAN (0 P0, 0 P1, 0 bypasses)")
        return 0
    if n_p0 > 0 or (args.strict and n_p1 > 0):
        term.err("vr-lint", f"FAILED ({n_p0} P0, {n_p1} P1)")
        return 1
    term.warn("vr-lint", f"PASS with warnings ({n_p0} P0, {n_p1} P1)")
    return 0
