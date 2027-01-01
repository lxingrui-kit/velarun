"""P1 memory, cache, cycle, VRAM/RAM, fragmentation, and resume hygiene lint rules."""
from __future__ import annotations

import ast
from typing import Sequence

from velarun.lint.ast_utils import (
    LintContext,
    _call_name,
    _expr_is_cpu,
    _handler_catches_oom,
    _has_file_pragma,
    _has_pragma,
    _is_cleanup_only_try_body,
    _is_silent_swallow_handler_body,
    _iter_direct_returned_nodes,
    _iter_effective_keywords,
    _iter_scope_exprs,
    _iter_scope_stmts,
    _looks_like_bound_method_attr,
    _root_attr_name,
)
from velarun.lint.config import (
    LINT_CONFIG,
    LintFinding,
    _ALLOW_CELERIS_RE,
    _ALLOW_NO_RESUME_RE,
    _CPU_CACHE_BUDGET_TOKENS,
    _CUSOLVER_LINALG_FUNCS,
    _DUPLICATED_MODEL_CFG_ATTRS,
)


def check_unclosed_celeris_in_scope(
    stmts: Sequence[ast.stmt],
    *,
    lines: list[str],
    path: str,
    findings: list[LintFinding],
    scope_stmts: Sequence[ast.stmt] | None = None,
) -> None:
    """Flag `Celeris(...)` / `InferenceEngine(...)` instantiated outside `with` without `.close()` / ownership transfer."""
    s_list = scope_stmts if scope_stmts is not None else list(_iter_scope_stmts(stmts))
    safe_call_ids: set[int] = set()
    assigned_vars: list[tuple[str, int, int]] = []
    all_celeris_calls: list[tuple[int, int, str]] = []
    closed_or_transferred: set[str] = set()

    for stmt in s_list:
        if isinstance(stmt, ast.With):
            for item in stmt.items:
                cexpr = item.context_expr
                if isinstance(cexpr, ast.Call) and _call_name(cexpr) in ("Celeris", "InferenceEngine"):
                    safe_call_ids.add(id(cexpr))
                elif isinstance(cexpr, ast.Name):
                    closed_or_transferred.add(cexpr.id)
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            for sub in _iter_direct_returned_nodes(stmt.value):
                if isinstance(sub, ast.Call) and _call_name(sub) in ("Celeris", "InferenceEngine"):
                    safe_call_ids.add(id(sub))
                elif isinstance(sub, ast.Name):
                    closed_or_transferred.add(sub.id)
        elif isinstance(stmt, ast.Assign):
            if isinstance(stmt.value, ast.Call) and _call_name(stmt.value) in ("Celeris", "InferenceEngine"):
                cid = id(stmt.value)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        assigned_vars.append((tgt.id, getattr(stmt.value, "lineno", 1), cid))
                        safe_call_ids.add(cid)
                    elif isinstance(tgt, (ast.Attribute, ast.Subscript)):
                        safe_call_ids.add(cid)
            if any(isinstance(t, (ast.Subscript, ast.Attribute)) for t in stmt.targets):
                for sub in _iter_direct_returned_nodes(stmt.value):
                    if isinstance(sub, ast.Name):
                        closed_or_transferred.add(sub.id)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if isinstance(stmt.value, ast.Call) and _call_name(stmt.value) in ("Celeris", "InferenceEngine"):
                cid = id(stmt.value)
                if isinstance(stmt.target, ast.Name):
                    assigned_vars.append((stmt.target.id, getattr(stmt.value, "lineno", 1), cid))
                    safe_call_ids.add(cid)
                elif isinstance(stmt.target, (ast.Attribute, ast.Subscript)):
                    safe_call_ids.add(cid)
            if isinstance(stmt.target, (ast.Subscript, ast.Attribute)):
                for sub in _iter_direct_returned_nodes(stmt.value):
                    if isinstance(sub, ast.Name):
                        closed_or_transferred.add(sub.id)

        for sub in _iter_scope_exprs(stmt):
            if isinstance(sub, ast.Call):
                cn = _call_name(sub)
                if cn in ("Celeris", "InferenceEngine"):
                    all_celeris_calls.append((id(sub), getattr(sub, "lineno", 1), cn))
                elif cn in ("close", "__exit__") and isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                    closed_or_transferred.add(sub.func.value.id)
                if cn in ("enter_context", "set_engine", "get_or_create_engine"):
                    for arg in list(sub.args) + [kw.value for kw in sub.keywords]:
                        if isinstance(arg, ast.Call) and _call_name(arg) in ("Celeris", "InferenceEngine"):
                            safe_call_ids.add(id(arg))
                        elif isinstance(arg, ast.Lambda) and isinstance(arg.body, ast.Call) and _call_name(arg.body) in ("Celeris", "InferenceEngine"):
                            safe_call_ids.add(id(arg.body))
                        elif isinstance(arg, ast.Name):
                            closed_or_transferred.add(arg.id)
                elif cn in ("append", "extend", "setdefault", "update"):
                    for arg in sub.args:
                        if isinstance(arg, ast.Name):
                            closed_or_transferred.add(arg.id)
                    for kw in sub.keywords:
                        if isinstance(kw.value, ast.Name):
                            closed_or_transferred.add(kw.value.id)
            elif isinstance(sub, ast.Yield) and sub.value is not None:
                for ysub in _iter_direct_returned_nodes(sub.value):
                    if isinstance(ysub, ast.Call) and _call_name(ysub) in ("Celeris", "InferenceEngine"):
                        safe_call_ids.add(id(ysub))
                    elif isinstance(ysub, ast.Name):
                        closed_or_transferred.add(ysub.id)

    for cid, ln, cn in all_celeris_calls:
        if cid not in safe_call_ids and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
            findings.append(
                LintFinding(
                    path=path,
                    lineno=ln,
                    priority="P1",
                    code="UNCLOSED_CELERIS_ENGINE",
                    message=(
                        f"`{cn}(...)` instantiated outside `with` without `.close()` risks leaking paged KV/CUDA Graph "
                        "memory! Wrap with `with Celeris(...) as eng:` or call `eng.close()` in `finally:`."
                    ),
                )
            )

    for var_name, ln, _cid in assigned_vars:
        if var_name not in closed_or_transferred and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
            findings.append(
                LintFinding(
                    path=path,
                    lineno=ln,
                    priority="P1",
                    code="UNCLOSED_CELERIS_ENGINE",
                    message=(
                        f"`{var_name} = Celeris(...)` instantiated outside `with` without `{var_name}.close()` in scope! "
                        "Use `with Celeris(...) as eng:` or close in `finally:` (or annotate `# vr-lint-allow: <reason>`)."
                    ),
                )
            )


def check_zero_trust_anti_bugs_in_scope(
    stmts: Sequence[ast.stmt],
    *,
    imported_names: set[str],
    lines: list[str],
    path: str,
    findings: list[LintFinding],
    enclosing_names: set[str] | None = None,
    scope_stmts: Sequence[ast.stmt] | None = None,
) -> None:
    """Single-pass Zero-Trust P1 checks: BOUND_METHOD_CYCLE_RESTORE, UNMANAGED_RESIDENT_ENGINE,
    RAW_RESIDENT_EXTRAS_PLUMBING, DUPLICATED_MODEL_CONFIG_GUESS, UNBOUNDED_CPU_TENSOR_CACHE,
    and UNMANAGED_PREFILL_CLOSURE_CACHE."""
    s_list = scope_stmts if scope_stmts is not None else list(_iter_scope_stmts(stmts))
    check_resident_extras = bool(imported_names & {"celeris", "Celeris", "velarun", "EvalBatchClient"})
    check_cfg_guess = bool(imported_names & {"celeris", "Celeris", "InferenceEngine"})

    bound_captures: dict[str, tuple[str, str]] = {}
    try_with_finally: list[ast.Try] = []
    has_celeris_ctor = False
    preloaded_engine_hits: list[int] = []
    resident_extras_hits: list[int] = []
    seen_re_lines: set[int] = set()
    cfg_guess_hits: list[tuple[int, str]] = []
    seen_guess_lines: set[int] = set()
    cpu_clone_calls: list[int] = []
    stores_into_cache_dict = False
    scope_tokens: set[str] = set(enclosing_names) if enclosing_names else set()
    pf_cache_writes: list[tuple[int, str]] = []
    cleared_bases: set[str] = set()
    seen_for_ids: set[int] = set()

    for stmt in s_list:
        # 1) BOUND_METHOD_CYCLE_RESTORE capture + try/finally collector
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                var = stmt.targets[0].id
                val = stmt.value
                if isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name):
                    obj_nm, attr_nm = val.value.id, val.attr
                    if obj_nm not in imported_names and _looks_like_bound_method_attr(attr_nm):
                        bound_captures[var] = (obj_nm, attr_nm)
                elif (
                    isinstance(val, ast.Call)
                    and isinstance(val.func, ast.Name)
                    and val.func.id == "getattr"
                    and len(val.args) >= 2
                    and isinstance(val.args[0], ast.Name)
                    and isinstance(val.args[1], ast.Constant)
                    and isinstance(val.args[1].value, str)
                ):
                    obj_nm, attr_nm = val.args[0].id, val.args[1].value
                    if obj_nm not in imported_names and _looks_like_bound_method_attr(attr_nm):
                        bound_captures[var] = (obj_nm, attr_nm)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript):
                    base = _root_attr_name(tgt.value).lower()
                    if "cache" in base or "store" in base or "hist" in base or "prefix" in base:
                        stores_into_cache_dict = True
        elif isinstance(stmt, ast.Try) and stmt.finalbody:
            try_with_finally.append(stmt)
        elif isinstance(stmt, ast.For) and id(stmt) not in seen_for_ids:
            # Walk each top-level `for` ONCE (O(N), avoiding O(depth * N) re-walking of nested loops).
            for fsub in ast.walk(stmt):
                if isinstance(fsub, ast.For):
                    seen_for_ids.add(id(fsub))
                elif isinstance(fsub, ast.Assign) and isinstance(fsub.value, ast.Call):
                    fcall_low = _call_name(fsub.value).lower()
                    if "prefill" in fcall_low and ("make_" in fcall_low or "build_" in fcall_low or "create_" in fcall_low):
                        for tgt in fsub.targets:
                            if isinstance(tgt, ast.Subscript):
                                bname = _root_attr_name(tgt.value).lower()
                                pf_cache_writes.append((getattr(fsub, "lineno", 1), bname))

        # Single expression traversal per statement feeding rules 2, 2a, 2b, 3, and 3b!
        for sub in _iter_scope_exprs(stmt):
            if isinstance(sub, ast.Name):
                scope_tokens.add(sub.id)
            elif isinstance(sub, ast.Attribute):
                scope_tokens.add(sub.attr)
            elif isinstance(sub, ast.Call):
                cn = _call_name(sub)
                scope_tokens.add(cn)
                if cn in ("Celeris", "InferenceEngine"):
                    has_celeris_ctor = True
                elif cn == "get" and isinstance(sub.func, ast.Attribute) and len(sub.args) >= 1 and isinstance(sub.args[0], ast.Constant):
                    arg0 = sub.args[0].value
                    if arg0 == "engine":
                        recv = _root_attr_name(sub.func.value).lower()
                        if "preloaded" in recv or "resident" in recv:
                            preloaded_engine_hits.append(getattr(sub, "lineno", 1))
                    elif check_resident_extras and arg0 == "resident_extras":
                        ln = getattr(sub, "lineno", 1)
                        if ln not in seen_re_lines:
                            seen_re_lines.add(ln)
                            resident_extras_hits.append(ln)
                elif (
                    check_cfg_guess
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "getattr"
                    and len(sub.args) >= 2
                    and isinstance(sub.args[1], ast.Constant)
                    and isinstance(sub.args[1].value, str)
                    and sub.args[1].value in _DUPLICATED_MODEL_CFG_ATTRS
                ):
                    ln = getattr(sub, "lineno", 1)
                    if ln not in seen_guess_lines:
                        seen_guess_lines.add(ln)
                        cfg_guess_hits.append((ln, sub.args[1].value))
                elif cn in ("_clone_hybrid_cache", "clone_hybrid_cache", "clone_cache"):
                    for kw in sub.keywords:
                        if (
                            kw.arg == "device"
                            and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                            and kw.value.value.lower() == "cpu"
                        ):
                            cpu_clone_calls.append(getattr(sub, "lineno", 1))
                elif isinstance(sub.func, ast.Attribute) and sub.func.attr in ("clear", "pop"):
                    cleared_bases.add(_root_attr_name(sub.func.value).lower())
            elif isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant):
                sval = sub.slice.value
                if sval == "engine":
                    recv = _root_attr_name(sub.value).lower()
                    if "preloaded" in recv or "resident" in recv:
                        preloaded_engine_hits.append(getattr(sub, "lineno", 1))
                elif check_resident_extras and sval == "resident_extras":
                    ln = getattr(sub, "lineno", 1)
                    if ln not in seen_re_lines:
                        seen_re_lines.add(ln)
                        resident_extras_hits.append(ln)

    # Emit 1) BOUND_METHOD_CYCLE_RESTORE
    if bound_captures and try_with_finally:
        for stmt in try_with_finally:
            finally_safe = False
            for fnode in stmt.finalbody:
                for sub in ast.walk(fnode):
                    if isinstance(sub, ast.Call) and _call_name(sub) == "delattr":
                        finally_safe = True
                        break
                    if isinstance(sub, ast.Attribute) and sub.attr == "__dict__":
                        finally_safe = True
                        break
                if finally_safe:
                    break
            if finally_safe:
                continue
            for fstmt in _iter_scope_stmts(stmt.finalbody):
                restored: tuple[str, str, str, int] | None = None
                if (
                    isinstance(fstmt, ast.Assign)
                    and len(fstmt.targets) == 1
                    and isinstance(fstmt.targets[0], ast.Attribute)
                    and isinstance(fstmt.targets[0].value, ast.Name)
                    and isinstance(fstmt.value, ast.Name)
                ):
                    obj_nm = fstmt.targets[0].value.id
                    attr_nm = fstmt.targets[0].attr
                    val_nm = fstmt.value.id
                    if bound_captures.get(val_nm) == (obj_nm, attr_nm):
                        restored = (obj_nm, attr_nm, val_nm, getattr(fstmt, "lineno", 1))
                elif (
                    isinstance(fstmt, ast.Expr)
                    and isinstance(fstmt.value, ast.Call)
                    and isinstance(fstmt.value.func, ast.Name)
                    and fstmt.value.func.id == "setattr"
                    and len(fstmt.value.args) == 3
                    and isinstance(fstmt.value.args[0], ast.Name)
                    and isinstance(fstmt.value.args[1], ast.Constant)
                    and isinstance(fstmt.value.args[1].value, str)
                    and isinstance(fstmt.value.args[2], ast.Name)
                ):
                    obj_nm = fstmt.value.args[0].id
                    attr_nm = fstmt.value.args[1].value
                    val_nm = fstmt.value.args[2].id
                    if bound_captures.get(val_nm) == (obj_nm, attr_nm):
                        restored = (obj_nm, attr_nm, val_nm, getattr(fstmt, "lineno", 1))
                if restored is not None:
                    obj_nm, attr_nm, val_nm, ln = restored
                    if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=ln,
                                priority="P1",
                                code="BOUND_METHOD_CYCLE_RESTORE",
                                message=(
                                    f"Restoring `{obj_nm}.{attr_nm} = {val_nm}` in `finally:` after capturing a bound method "
                                    f"stores `{obj_nm}` inside `{obj_nm}.__dict__`, creating a self-reference cycle that pins GPU "
                                    f"caches in VRAM! Use `delattr({obj_nm}, {attr_nm!r})` (when not originally in `{obj_nm}.__dict__`) "
                                    "or annotate `# vr-lint-allow: <reason>`."
                                ),
                            )
                        )

    # Emit 2) UNMANAGED_RESIDENT_ENGINE
    if has_celeris_ctor and preloaded_engine_hits:
        for ln in preloaded_engine_hits:
            if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P1",
                        code="UNMANAGED_RESIDENT_ENGINE",
                        message=(
                            '`preloaded.get("engine")` alongside `Celeris(...)` misses VelaRun\'s managed resident engine '
                            "slot (`ctx.get_or_create_engine(...)`), risking duplicate fixed VRAM pool allocations! "
                            "Use `ctx.get_or_create_engine(...)` or `# vr-lint-allow: <reason>`."
                        ),
                    )
                )

    # Emit 2a) RAW_RESIDENT_EXTRAS_PLUMBING
    for hit_ln in resident_extras_hits:
        if not _has_pragma(lines, hit_ln, _ALLOW_CELERIS_RE):
            findings.append(
                LintFinding(
                    path=path,
                    lineno=hit_ln,
                    priority="P1",
                    code="RAW_RESIDENT_EXTRAS_PLUMBING",
                    message=(
                        'Raw dict `preloaded["resident_extras"]` plumbing is error-prone! Pass strongly-typed '
                        "`ResidentModelContext` (`slots=True`) and use `ctx.get_or_create_engine(...)` / "
                        "`ctx.close_engine()` / `ctx.shared_cache` (or `# vr-lint-allow: <reason>`)."
                    ),
                )
            )

    # Emit 2b) DUPLICATED_MODEL_CONFIG_GUESS
    for ln, attr_s in cfg_guess_hits:
        if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
            findings.append(
                LintFinding(
                    path=path,
                    lineno=ln,
                    priority="P1",
                    code="DUPLICATED_MODEL_CONFIG_GUESS",
                    message=(
                        f"Hand-rolled `getattr(..., {attr_s!r})` duplicates HF config field guessing and breaks "
                        "across model families (Granite vs Nemotron-H vs Mamba2)! Use Single-Source "
                        "`celeris.inspect_model_geometry(model)` / `adapter.geometry` or `# vr-lint-allow: <reason>`."
                    ),
                )
            )

    # Emit 3) UNBOUNDED_CPU_TENSOR_CACHE
    if cpu_clone_calls and stores_into_cache_dict and not (scope_tokens & _CPU_CACHE_BUDGET_TOKENS):
        for ln in cpu_clone_calls:
            if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P1",
                        code="UNBOUNDED_CPU_TENSOR_CACHE",
                        message=(
                            "Cloning GPU cache tensors to CPU and storing into a dict without a byte-budget / LRU eviction "
                            "cap risks Host-RAM OOM-kill via glibc arena pinning! Enforce a byte cap (`max_bytes`/`nbytes` + "
                            "eviction) or use `HybridPrefixCache(max_cpu_mb=...)` (or `# vr-lint-allow: <reason>`)."
                        ),
                    )
                )

    # Emit 3b) UNMANAGED_PREFILL_CLOSURE_CACHE
    managed_cache_tokens = {"ManagedLRUCache", "ByteBudgetCache", "create_cache", "HybridPrefixCache", "ProcessMemoryGC"}
    if pf_cache_writes and not (scope_tokens & managed_cache_tokens):
        for ln, bname in pf_cache_writes:
            if bname in cleared_bases:
                continue
            if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P1",
                        code="UNMANAGED_PREFILL_CLOSURE_CACHE",
                        message=(
                            f"Plain dict `{bname}[...]` caches prefill closures/states across loop arms without `.clear()` "
                            "or engine-managed eviction, leaking GPU/CPU prefix caches! Use `eng.create_cache(...)` / "
                            "`ManagedLRUCache` / `ByteBudgetCache` or clear between arms (or `# vr-lint-allow: <reason>`)."
                        ),
                    )
                )


def check_hygiene_node(
    ctx: LintContext,
    node: ast.AST,
    *,
    env: dict[str, object],
    scope_celeris_vars: set[str],
    scope_cpu_vars: set[str],
    in_loop: bool,
    loop_ln: int,
    loop_depth: int,
    oom_try_flagged: bool,
    findings: list[LintFinding],
) -> None:
    """Evaluate all P1 hygiene rules on a single AST node."""
    lines = ctx.lines
    path = ctx.path
    is_internal = ctx.is_internal
    is_test = ctx.is_test

    # FRAGILE_CACHE_ATTR_ACCESS (attribute form)
    if (
        not is_internal
        and not is_test
        and isinstance(node, ast.Attribute)
        and node.attr in ("recurrent_states", "conv_states")
        and isinstance(node.value, ast.Subscript)
        and isinstance(node.value.value, ast.Attribute)
        and node.value.value.attr == "layers"
    ):
        ln_fc = getattr(node, "lineno", 1)
        if not _has_pragma(lines, ln_fc, _ALLOW_CELERIS_RE):
            findings.append(
                LintFinding(
                    path=path,
                    lineno=ln_fc,
                    priority="P1",
                    code="FRAGILE_CACHE_ATTR_ACCESS",
                    message=(
                        f"Direct `cache.layers[...].{node.attr}` breaks across HF DynamicCache / MambaCache / FLA Cache "
                        "versions; use `celeris.get_recurrent_state` / `celeris.get_conv_state` (or `# vr-lint-allow: <reason>`)."
                    ),
                )
            )

    if isinstance(node, ast.Call):
        ln = getattr(node, "lineno", 1)
        cname = _call_name(node)
        eff_kws = _iter_effective_keywords(node, env)

        # UNCHECKED_CHAT_TEMPLATE_THINKING_KWARG (P1)
        if (
            not is_internal
            and not is_test
            and cname == "apply_chat_template"
            and isinstance(node.func, ast.Attribute)
        ):
            kw_names_ct = {k for k, *_ in eff_kws}
            bad_think = sorted(kw_names_ct & {"enable_thinking", "thinking", "thinking_enabled"})
            if bad_think and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P1",
                        code="UNCHECKED_CHAT_TEMPLATE_THINKING_KWARG",
                        message=(
                            f"Direct `apply_chat_template(..., {bad_think[0]}=...)` silently fails across model "
                            "families (Qwen3.5 uses `enable_thinking`, RWKV7 uses `thinking`, Nemotron uses "
                            "`/no_think` system prompt — Jinja2 drops unknown kwargs without error)! "
                            "Use `celeris.render_chat(tok, messages, thinking=False)` for cross-family verified control "
                            "(or annotate `# celeris-allow: <reason>`)."
                        ),
                    )
                )

        # MANUAL_BS_CONTROL_BOILERPLATE (P1)
        if (
            cname == "EvalBatchClient"
            and ctx.has_declarative_celeris
            and ctx.is_eval_script
            and not is_internal
            and not is_test
            and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE)
        ):
            findings.append(
                LintFinding(
                    path=path,
                    lineno=ln,
                    priority="P1",
                    code="MANUAL_BS_CONTROL_BOILERPLATE",
                    message=(
                        "Manual `EvalBatchClient(...)` boilerplate is unnecessary when using `Celeris(...)`! "
                        "`Celeris` auto-manages VRAM pool sizing & `velarun` BS IPC declaratively; delete "
                        "manual BS wiring or use `override=EngineOverride(...)` / `# celeris-allow: <reason>`."
                    ),
                )
            )

        # FRAGMENTED_BENCH_LOOP & SERIAL_PREFILL_FN_CALLBACK (P1)
        if ctx.uses_ecosystem and not is_internal and not is_test and cname == "generate" and isinstance(node.func, ast.Attribute):
            recv_low = _root_attr_name(node.func.value).lower()
            is_cel_recv = (recv_low in scope_celeris_vars) or (recv_low in ("eng", "engine", "celeris"))
            if is_cel_recv:
                if loop_depth >= 2 and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P1",
                            code="FRAGMENTED_BENCH_LOOP",
                            message=(
                                "`engine.generate(...)` called inside nested loops (depth >= 2) fragments a large "
                                "decode pool into tiny `sub=X/12` micro-batches! Flatten all decode-compatible arms "
                                "& benches into ONE `engine.generate(all_items)` using per-item `max_new_tokens` "
                                "and `prefill_group` (or annotate `# celeris-allow: <reason>` if global decode hooks "
                                "require per-arm isolation)."
                            ),
                        )
                    )
                kw_names_set = {k for k, *_ in eff_kws}
                if (
                    "prefill_fn" in kw_names_set
                    and "prefill_batch_fn" not in kw_names_set
                    and not ctx.uses_segmented_prefill
                    and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE)
                ):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P1",
                            code="SERIAL_PREFILL_FN_CALLBACK",
                            message=(
                                "`engine.generate(..., prefill_fn=...)` without `prefill_batch_fn=...` forces "
                                "`B=1` serial prefill (~50% GPU util ceiling)! Supply `prefill_batch_fn` (auto-"
                                "grouped by `prefill_group`) or `SegmentedPrefillRunner` (or `# celeris-allow: <reason>`)."
                            ),
                        )
                    )

        # PREFILL_FULL_VOCAB_LOGITS (P1)
        if (
            (ctx.is_gpu_helper or ctx.uses_inference)
            and (ctx.uses_ecosystem or ctx.imports_ml_gpu)
            and not is_internal
            and not is_test
            and (len(node.args) > 0 or len(node.keywords) > 0)
        ):
            model_call_label: str | None = None
            if (
                isinstance(node.func, ast.Name)
                and node.func.id.lower() in ctx.model_var_names
                and node.func.id.lower() not in scope_celeris_vars
            ):
                model_call_label = node.func.id
            elif isinstance(node.func, ast.Attribute):
                attr_low = node.func.attr.lower()
                if attr_low == "forward":
                    recv_name = _root_attr_name(node.func.value).lower()
                    if (
                        recv_name in ctx.model_var_names
                        and recv_name not in scope_celeris_vars
                        and (recv_name != "m" or isinstance(node.func.value, ast.Name))
                    ):
                        model_call_label = f"{recv_name}.forward"
                elif attr_low in ctx.model_var_names and attr_low != "m" and attr_low not in scope_celeris_vars:
                    recv_name = _root_attr_name(node.func.value)
                    model_call_label = f"{recv_name}.{node.func.attr}" if recv_name else node.func.attr

            if model_call_label is not None:
                kw_names = {k for k, *_ in eff_kws}
                if "logits_to_keep" not in kw_names and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P1",
                            code="PREFILL_FULL_VOCAB_LOGITS",
                            message=(
                                f"Direct `{model_call_label}(...)` forward call without `logits_to_keep=1` materializes "
                                "full [B, L, V] logits (multi-GiB OOM risk on L4); pass `logits_to_keep=1` or "
                                "annotate `# celeris-allow: <reason>`."
                            ),
                        )
                    )
                # RAW_MODEL_CACHE_KWARG (P1): hardcoded `cache=` / `past_key_values=` / `cache_params=` on raw model()
                # breaks silently across transformers v5 (`cache=`) vs FLA/RWKV7 (`past_key_values=`) via `**kwargs`!
                raw_cache_kws = sorted(kw_names & {"cache", "past_key_values", "cache_params"})
                if (
                    raw_cache_kws
                    and ctx.imports_celeris
                    and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE)
                ):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P1",
                            code="RAW_MODEL_CACHE_KWARG",
                            message=(
                                f"Direct `{model_call_label}(..., {raw_cache_kws[0]}=...)` risks silent `**kwargs` "
                                "cache dropping across transformers v5 (`cache=`) vs FLA/RWKV7 (`past_key_values=`)! "
                                "Use `adapter.forward_prefill(...)` or `**adapter.cache_kwargs(cache)` "
                                "(or annotate `# celeris-allow: <reason>`)."
                            ),
                        )
                    )

        # GPU_SMALL_BATCH_CUSOLVER (P1)
        if (
            in_loop
            and not is_internal
            and not is_test
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _CUSOLVER_LINALG_FUNCS
        ):
            recv_attr = _root_attr_name(node.func.value).lower()
            is_linalg_call = (recv_attr == "linalg") or (node.func.attr == "svd" and recv_attr == "torch")
            if is_linalg_call:
                arg0: ast.AST | None = node.args[0] if node.args else None
                if arg0 is None:
                    for kw in node.keywords:
                        if kw.arg in ("input", "A"):
                            arg0 = kw.value
                            break
                if (
                    arg0 is not None
                    and not _expr_is_cpu(arg0, scope_cpu_vars)
                    and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE)
                    and not _has_pragma(lines, loop_ln, _ALLOW_CELERIS_RE)
                ):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P1",
                            code="GPU_SMALL_BATCH_CUSOLVER",
                            message=(
                                f"`torch.linalg.{node.func.attr}(...)` on non-`.cpu()` tensor inside a loop risks "
                                "severe GPU cuSOLVER small-batch stalls & workspace OOM! Use "
                                "`velarun.worker.linalg.batched_gram_svdvals` / `batched_top_r_left_singular` or `.cpu()`."
                            ),
                        )
                    )

        # FRAGILE_CACHE_ATTR_ACCESS (`isinstance(..., DynamicCache)`)
        if (
            not is_internal
            and not is_test
            and isinstance(node.func, ast.Name)
            and node.func.id == "isinstance"
            and len(node.args) >= 2
        ):
            type_arg = node.args[1]
            type_elts = type_arg.elts if isinstance(type_arg, ast.Tuple) else [type_arg]
            checks_dynamic_cache = any(
                (isinstance(e, ast.Name) and e.id == "DynamicCache")
                or (isinstance(e, ast.Attribute) and e.attr == "DynamicCache")
                for e in type_elts
            )
            if checks_dynamic_cache and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P1",
                        code="FRAGILE_CACHE_ATTR_ACCESS",
                        message=(
                            "`isinstance(..., DynamicCache)` breaks on FLA `Cache`, `MambaCache`, and hybrid caches; "
                            "use `celeris.get_recurrent_state` / `celeris.get_conv_state` or duck-typing "
                            "(or annotate `# vr-lint-allow: <reason>`)."
                        ),
                    )
                )

        # UNCOALESCED_RESIDENT_GROUP (P1): Job(..., resident_group=...) without `entry='mod:fn'`
        # cannot be auto-coalesced by `velarun.Scheduler` into 1 process (spawns duplicate model weight processes).
        if (
            not is_internal
            and not is_test
            and cname == "Job"
            and (ctx.uses_ecosystem or bool(ctx.imported_names & {"Job", "Manifest", "Scheduler", "velarun"}))
        ):
            has_res_grp = False
            has_entry = False
            is_cpu_job = False
            for kw_name, _vnode, ok_c, val, _kln in eff_kws:
                if kw_name == "resident_group":
                    if not (ok_c and (val is None or val == "")):
                        has_res_grp = True
                elif kw_name in ("entry", "stream_entry"):
                    if not (ok_c and (val is None or val == "")):
                        has_entry = True
                elif kw_name == "cpu":
                    if ok_c and bool(val):
                        is_cpu_job = True
            if (
                has_res_grp
                and not has_entry
                and not is_cpu_job
                and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE)
                and not _has_file_pragma(lines, "UNCOALESCED_RESIDENT_GROUP")
            ):
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P1",
                        code="UNCOALESCED_RESIDENT_GROUP",
                        message=(
                            "`Job(..., resident_group=...)` without `entry='pkg.mod:fn'` cannot be auto-coalesced "
                            "by `velarun.Scheduler` into a single-process resident worker (spawns duplicate model-weight "
                            "subprocesses)! Declare `entry='pkg.mod:run_fn', payload={...}` for 1-process zero-copy "
                            "weight sharing (or annotate `# vr-lint-allow: <reason>`)."
                        ),
                    )
                )

        # UNBOUNDED_CPU_TENSOR_CACHE (`HybridPrefixCache(max_cpu_mb=0 or > max_cpu_cache_mb)`)
        if not is_internal and not is_test and cname == "HybridPrefixCache":
            max_mb = int(LINT_CONFIG["max_cpu_cache_mb"])
            for kw_name, _vnode, ok_c, val, kln in eff_kws:
                if kw_name == "max_cpu_mb" and ok_c and isinstance(val, (int, float)):
                    if (val <= 0 or val > max_mb) and not _has_pragma(lines, kln, _ALLOW_CELERIS_RE):
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=kln,
                                priority="P1",
                                code="UNBOUNDED_CPU_TENSOR_CACHE",
                                message=(
                                    f"`HybridPrefixCache(max_cpu_mb={val})` disables or over-allocates the CPU prefix "
                                    f"cache budget (>{max_mb} MiB risks Host-RAM OOM-kill on Colab/L4); keep `max_cpu_mb` "
                                    f"in `(0, {max_mb}]` or annotate `# vr-lint-allow: <reason>`."
                                ),
                            )
                        )

    # BROAD_EXCEPT_SWALLOWS_CODE_BUGS (P1)
    if (
        isinstance(node, ast.Try)
        and (ctx.uses_ecosystem or ctx.imports_ml_gpu)
        and not is_internal
        and not is_test
        and not oom_try_flagged
        and not _is_cleanup_only_try_body(node.body)
    ):
        for handler in node.handlers:
            if not _handler_catches_oom(handler):
                continue
            if not _is_silent_swallow_handler_body(handler.body):
                continue
            hln = getattr(handler, "lineno", 1)
            if _has_pragma(lines, hln, _ALLOW_CELERIS_RE):
                continue
            findings.append(
                LintFinding(
                    path=path,
                    lineno=hln,
                    priority="P1",
                    code="BROAD_EXCEPT_SWALLOWS_CODE_BUGS",
                    message=(
                        "Silent broad `except Exception:` hides programming bugs (`ImportError`, `AttributeError`, "
                        "`KeyError`, `TypeError`) as empty defaults! Catch specific runtime exceptions "
                        "(e.g. `except (OSError, ValueError):`) or annotate `# vr-lint-allow: <reason>`."
                    ),
                )
            )


def check_hygiene_module(ctx: LintContext, findings: list[LintFinding]) -> None:
    """Module-level P1 check: MISSING_ITEM_RESUME."""
    if (
        ctx.is_eval_script
        and ctx.uses_inference
        and ctx.writes_json
        and not ctx.has_resume
        and not _has_pragma(ctx.lines, 1, _ALLOW_NO_RESUME_RE, whole_file=True)
        and not _has_file_pragma(ctx.lines, "MISSING_ITEM_RESUME")
    ):
        findings.append(
            LintFinding(
                path=ctx.path,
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
