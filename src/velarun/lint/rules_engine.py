"""Celeris & VelaRun P0 anti-bypass, scheduler, and dynamic batch-size lint rules."""
from __future__ import annotations

import ast

from velarun.lint.ast_utils import (
    LintContext,
    _call_name,
    _const_val,
    _handler_catches_oom,
    _handler_reraises_oom,
    _has_file_pragma,
    _has_pragma,
    _is_len_call,
    _is_single_item_expr,
    _is_spoof_env_key,
    _iter_effective_keywords,
    _root_attr_name,
    _small_bs_cap_literal,
    _try_body_may_run_gpu,
)
from velarun.lint.config import (
    LINT_CONFIG,
    LintFinding,
    _ALLOW_CELERIS_RE,
    _ALLOW_NO_RESUME_RE,
    _FORBIDDEN_GUARD_SYMBOLS,
    _LAUNCHER_FILENAME_RE,
    _NON_DECODE_RUN_OWNERS,
    _NON_LLM_SCORER_OWNERS,
    _SCHED_MARKERS,
    _SHELL_DIRECT_WORKER_RE,
    _VRAM_TIER_NAMES,
)


def lint_shell_source(source: str, *, path: str = "<shell>") -> list[LintFinding]:
    """Scan shell wrapper scripts for direct GPU worker invocations bypassing `velarun.Scheduler` / `vr-par`."""
    findings: list[LintFinding] = []
    lines = source.splitlines()
    active_code = "\n".join(
        ln.split("#", 1)[0] for ln in lines if ln.strip() and not ln.strip().startswith("#")
    )
    if any(tok in active_code for tok in _SCHED_MARKERS):
        return findings
    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _SHELL_DIRECT_WORKER_RE.search(stripped):
            if any(fl in stripped for fl in ("--dry-run", "--self-check", "--cpu-preflight", "--help")):
                continue
            findings.append(
                LintFinding(
                    path=path,
                    lineno=idx,
                    priority="P0",
                    code="BYPASSED_VELARUN_SCHEDULER",
                    message=(
                        "[A-CLASS ZERO-EXCEPTION] Shell script invokes an evaluation/benchmark worker directly, "
                        "bypassing `velarun.Scheduler` / `vr-par` (pragmas ignored). Route through `vr-par` / `velarun.Scheduler`."
                    ),
                )
            )
    return findings


def check_engine_node(
    ctx: LintContext,
    node: ast.AST,
    *,
    env: dict[str, object],
    scope_celeris_vars: set[str],
    scope_len_vars: set[str],
    in_loop: bool,
    loop_ln: int,
    findings: list[LintFinding],
) -> bool:
    """Evaluate all P0 Celeris/VelaRun anti-bypass & BS rules on a single AST node.

    Returns True if `OOM_SWALLOWED_IN_EXCEPT` fired on this `ast.Try` node (suppresses duplicate P1).
    """
    lines = ctx.lines
    path = ctx.path
    is_internal = ctx.is_internal
    is_test = ctx.is_test

    # DISCARDED_POLL_BATCH_RESULT (P0)
    if (
        not is_internal
        and not is_test
        and isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "poll_batch"
    ):
        ln_pb = getattr(node.value, "lineno", getattr(node, "lineno", 1))
        if not _has_pragma(lines, ln_pb, _ALLOW_CELERIS_RE):
            findings.append(
                LintFinding(
                    path=path,
                    lineno=ln_pb,
                    priority="P0",
                    code="DISCARDED_POLL_BATCH_RESULT",
                    message=(
                        "Return value of `poll_batch(...)` is discarded! Assign `bs = ctl.poll_batch(...)` "
                        "and slice your next batch using `bs` so Scheduler dynamic upshift/downshift takes effect."
                    ),
                )
            )

    # Spoofing VR_EVAL_BS_* / VR_SCHED_* via os.environ[...] = ...
    if not is_internal and not is_test and isinstance(node, ast.Subscript):
        if (
            isinstance(node.ctx, (ast.Store, ast.Del))
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "environ"
        ):
            ok_k, kval = _const_val(node.slice, env)
            if ok_k and _is_spoof_env_key(str(kval)):
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=getattr(node, "lineno", 1),
                        priority="P0",
                        code="BYPASS_STRICT_GUARD",
                        message=(
                            f"Direct mutation of `{kval}` is FORBIDDEN outside `velarun.Scheduler`; "
                            "do not spoof Scheduler IPC env vars."
                        ),
                    )
                )

    # References to internal strict-guard symbols
    if not is_internal and not is_test:
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_GUARD_SYMBOLS:
            findings.append(
                LintFinding(
                    path=path,
                    lineno=getattr(node, "lineno", 1),
                    priority="P0",
                    code="BYPASS_STRICT_GUARD",
                    message=f"Referencing strict-guard symbol `{node.id}` is FORBIDDEN in non-test code.",
                )
            )
        elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_GUARD_SYMBOLS:
            findings.append(
                LintFinding(
                    path=path,
                    lineno=getattr(node, "lineno", 1),
                    priority="P0",
                    code="BYPASS_STRICT_GUARD",
                    message=f"Accessing strict-guard attribute `{node.attr}` is FORBIDDEN in non-test code.",
                )
            )

    if isinstance(node, ast.Call):
        ln = getattr(node, "lineno", 1)
        cname = _call_name(node)
        eff_kws = _iter_effective_keywords(node, env)

        # MANUAL_LOW_LEVEL_ALLOC (P0)
        if not is_internal and not is_test:
            if isinstance(node.func, ast.Attribute) and node.func.attr in (
                "caching_allocator_alloc",
                "caching_allocator_delete",
                "malloc",
                "calloc",
                "realloc",
                "free",
            ):
                recv_txt = (ast.unparse(node.func.value) if hasattr(ast, "unparse") else "").lower()
                if any(tok in recv_txt for tok in ("libc", "cdll", "ctypes", "torch.cuda", "cuda")):
                    if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=ln,
                                priority="P0",
                                code="MANUAL_LOW_LEVEL_ALLOC",
                                message=(
                                    f"Manual low-level memory allocator call `{recv_txt}.{node.func.attr}()` is "
                                    "FORBIDDEN in user/probe code! Let the engine's GC / `ManagedLRUCache` / "
                                    "`ResourceScope` manage memory automatically."
                                ),
                            )
                        )

        # os.environ.update / setdefault / os.putenv spoofing
        if not is_internal and not is_test:
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("update", "setdefault"):
                if isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "environ":
                    spoofed_keys: list[str] = []
                    if node.func.attr == "setdefault" and node.args:
                        ok_sk, skv = _const_val(node.args[0], env)
                        if ok_sk and _is_spoof_env_key(str(skv)):
                            spoofed_keys.append(str(skv))
                    elif node.func.attr == "update":
                        if node.args:
                            ok_d, dv = _const_val(node.args[0], env)
                            if ok_d and isinstance(dv, dict):
                                for dk in dv:
                                    if _is_spoof_env_key(str(dk)):
                                        spoofed_keys.append(str(dk))
                        for kw_name, _vnode, _ok, _val, _kln in eff_kws:
                            if _is_spoof_env_key(kw_name):
                                spoofed_keys.append(kw_name)
                    for sk in sorted(set(spoofed_keys)):
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=ln,
                                priority="P0",
                                code="BYPASS_STRICT_GUARD",
                                message=(
                                    f"Mutation of `{sk}` via `environ.{node.func.attr}(...)` is FORBIDDEN "
                                    "outside `velarun.Scheduler`; do not spoof Scheduler IPC env vars."
                                ),
                            )
                        )
            elif cname == "putenv" and node.args:
                owner = _root_attr_name(node.func.value).lower() if isinstance(node.func, ast.Attribute) else ""
                if owner in ("", "os"):
                    ok_pk, pkv = _const_val(node.args[0], env)
                    if ok_pk and _is_spoof_env_key(str(pkv)):
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=ln,
                                priority="P0",
                                code="BYPASS_STRICT_GUARD",
                                message=(
                                    f"Mutation of `{pkv}` via `os.putenv(...)` is FORBIDDEN outside `velarun.Scheduler`."
                                ),
                            )
                        )

        # EvalBatchClient max_batch_size=1 / hardcoded small cap (A-CLASS ZERO-EXCEPTION)
        if cname == "EvalBatchClient":
            if len(node.args) >= 3:
                ok_p, pval = _const_val(node.args[2], env)
                if ok_p and pval == 1:
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P0",
                            code="LOCKED_EVAL_BS_ONE",
                            message=(
                                "[A-CLASS ZERO-EXCEPTION] EvalBatchClient(..., 1) locks max_batch_size=1 "
                                "and defeats hot upshifting (pragmas ignored)."
                            ),
                        )
                    )
            for kw_name, vnode, ok_c, val, kln in eff_kws:
                if kw_name == "max_batch_size":
                    if ok_c and val == 1:
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=kln,
                                priority="P0",
                                code="LOCKED_EVAL_BS_ONE",
                                message=(
                                    "[A-CLASS ZERO-EXCEPTION] EvalBatchClient(max_batch_size=1) is a hollow bypass "
                                    "locking batch size to 1 (pragmas ignored)."
                                ),
                            )
                        )
                    elif not is_internal and not is_test:
                        small_cap = _small_bs_cap_literal(vnode, env)
                        if small_cap is not None:
                            findings.append(
                                LintFinding(
                                    path=path,
                                    lineno=kln,
                                    priority="P0",
                                    code="HARDCODED_BS_CAP",
                                    message=(
                                        f"[A-CLASS ZERO-EXCEPTION] Hardcoded small BS ceiling `max_batch_size` "
                                        f"(contains {small_cap} <= 64) throttles 40G-96G GPUs (pragmas ignored)! "
                                        "Omit `EvalBatchClient` (let `Celeris` own BS automatically) or use `max_batch_size=0`."
                                    ),
                                )
                            )

        # poll_batch(..., cap=1 / small hardcoded cap)
        if cname == "poll_batch":
            for kw_name, vnode, ok_c, val, kln in eff_kws:
                if kw_name == "cap":
                    if ok_c and val == 1:
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=kln,
                                priority="P0",
                                code="LOCKED_EVAL_BS_ONE",
                                message="[A-CLASS ZERO-EXCEPTION] `poll_batch(..., cap=1)` artificially clamps dynamic upshift to B=1 (pragmas ignored).",
                            )
                        )
                    elif not is_internal and not is_test:
                        small_cap = _small_bs_cap_literal(vnode, env)
                        if small_cap is not None:
                            findings.append(
                                LintFinding(
                                    path=path,
                                    lineno=kln,
                                    priority="P0",
                                    code="HARDCODED_BS_CAP",
                                    message=(
                                        f"[A-CLASS ZERO-EXCEPTION] `poll_batch(..., cap=...)` hardcodes a small BS cap "
                                        f"({small_cap} <= 64) that starves large-VRAM GPUs (pragmas ignored)! "
                                        "Let `Celeris` manage BS declaratively without `cap=`."
                                    ),
                                )
                            )

        # BYPASS_CELERIS_GENERATE (P0)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "generate":
            owner = _root_attr_name(node.func.value).lower()
            if (
                owner in ctx.model_var_names
                and owner not in _NON_LLM_SCORER_OWNERS
                and owner not in scope_celeris_vars
                and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE)
            ):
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
        elif (
            isinstance(node.func, ast.Call)
            and isinstance(node.func.func, ast.Name)
            and node.func.func.id == "getattr"
            and len(node.func.args) >= 2
        ):
            ok_g, gval = _const_val(node.func.args[1], env)
            if ok_g and gval == "generate" and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P0",
                        code="BYPASS_CELERIS_GENERATE",
                        message="Indirect `getattr(..., 'generate')(...)` bypasses Celeris continuous batching.",
                    )
                )

        # SERIAL_SINGLE_ITEM_DECODE (P0)
        if in_loop and not is_internal and not is_test and isinstance(node.func, ast.Attribute):
            owner = _root_attr_name(node.func.value).lower()
            if (
                (cname == "generate")
                or (cname == "run" and (ctx.uses_ecosystem or ctx.uses_inference) and owner not in _NON_DECODE_RUN_OWNERS)
            ):
                target_arg: ast.AST | None = node.args[0] if node.args else None
                if target_arg is None:
                    for kw in node.keywords:
                        if kw.arg in ("prompts", "items"):
                            target_arg = kw.value
                            break
                if (
                    target_arg is not None
                    and _is_single_item_expr(target_arg, env)
                    and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE)
                    and not _has_pragma(lines, loop_ln, _ALLOW_CELERIS_RE)
                ):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P0",
                            code="SERIAL_SINGLE_ITEM_DECODE",
                            message=(
                                f"Serial B=1 decode inside loop (`{owner}.{cname}([single_item])`) defeats "
                                "continuous batching! Pass the full item list into a single `Celeris.generate(items)` call."
                            ),
                        )
                    )

        # MISSING_BATCH_CTL_WIRE / HARDCODED_POOL_CAP / HARDCODED_PREFILL_CHUNK (P0)
        if (
            not is_internal
            and not is_test
            and cname in ("Celeris", "InferenceEngine", "ContinuousBatchDecoder")
        ):
            bctl_entries = [(ok_c, val, kln) for k, _vn, ok_c, val, kln in eff_kws if k == "batch_ctl"]
            explicitly_disabled_ctl = any(
                ok_c and val in (None, False, "none") for ok_c, val, _kln in bctl_entries
            )
            if ctx.imports_velarun:
                missing_or_none = ((not bctl_entries) or explicitly_disabled_ctl) if cname == "ContinuousBatchDecoder" else explicitly_disabled_ctl
                if missing_or_none and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P0",
                            code="MISSING_BATCH_CTL_WIRE",
                            message=(
                                f"`{cname}(...)` explicitly disabled `batch_ctl` (or omitted it on low-level `ContinuousBatchDecoder`); "
                                "leave `batch_ctl='auto'` on `Celeris(...)` or wire a live `EvalBatchClient`."
                            ),
                        )
                    )
            if cname in ("Celeris", "InferenceEngine") and (ctx.uses_ecosystem or ctx.imports_celeris):
                has_override_kw = any(k == "override" for k, *_ in eff_kws)
                if not has_override_kw:
                    for kw_name, _vnode, ok_c, val, kln in eff_kws:
                        if kw_name == "num_blocks" and ok_c and isinstance(val, int) and val > 0:
                            if not _has_pragma(lines, kln, _ALLOW_CELERIS_RE):
                                findings.append(
                                    LintFinding(
                                        path=path,
                                        lineno=kln,
                                        priority="P0",
                                        code="HARDCODED_POOL_CAP",
                                        message=(
                                            f"Hardcoded `Celeris(..., num_blocks={val})` disables auto unified VRAM pool sizing "
                                            "and locks 40G-96G GPUs to a tiny KV pool! Omit `num_blocks` (default auto) or "
                                            "use explicit `override=EngineOverride(num_blocks=..., reason=...)` / `# celeris-allow: <reason>`."
                                        ),
                                    )
                                )
                        elif kw_name == "vram_utilization" and ok_c and val is None:
                            if not _has_pragma(lines, kln, _ALLOW_CELERIS_RE):
                                findings.append(
                                    LintFinding(
                                        path=path,
                                        lineno=kln,
                                        priority="P0",
                                        code="HARDCODED_POOL_CAP",
                                        message=(
                                            "Hardcoded `Celeris(..., vram_utilization=None)` disables auto unified VRAM pool sizing! "
                                            "Omit `vram_utilization` (default `'auto'`) or use `override=EngineOverride(...)` / `# celeris-allow: <reason>`."
                                        ),
                                    )
                                )
                        elif kw_name == "chunk_size" and ok_c and isinstance(val, int) and val > 0:
                            if not _has_pragma(lines, kln, _ALLOW_CELERIS_RE):
                                findings.append(
                                    LintFinding(
                                        path=path,
                                        lineno=kln,
                                        priority="P0",
                                        code="HARDCODED_PREFILL_CHUNK",
                                        message=(
                                            f"Hardcoded `Celeris(..., chunk_size={val})` bypasses continuous VRAM-aware "
                                            "auto prefill chunking and OOM halving! Omit `chunk_size` (default `'auto'`) or "
                                            "use explicit `override=EngineOverride(chunk_size=..., reason=...)` / `# celeris-allow: <reason>`."
                                        ),
                                    )
                                )

        if (
            not is_internal
            and not is_test
            and cname == "SegmentedPrefillRunner"
            and (ctx.uses_ecosystem or ctx.imports_celeris)
        ):
            for kw_name, _vnode, ok_c, val, kln in eff_kws:
                if kw_name == "chunk_size" and ok_c and isinstance(val, int) and val > 0:
                    if not _has_pragma(lines, kln, _ALLOW_CELERIS_RE):
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=kln,
                                priority="P0",
                                code="HARDCODED_PREFILL_CHUNK",
                                message=(
                                    f"Hardcoded `SegmentedPrefillRunner(..., chunk_size={val})` disables automatic "
                                    "VRAM-aware chunk sizing & OOM halving! Omit `chunk_size` (default `'auto'`) "
                                    "or annotate `# celeris-allow: <reason>`."
                                ),
                            )
                        )

        # Static batch_size=1 / init_batch_size=1 (A-CLASS ZERO-EXCEPTION)
        if ctx.uses_ecosystem and not is_internal and not is_test and cname in ("generate", "run"):
            for kw_name, _vnode, ok_c, val, kln in eff_kws:
                if kw_name in ("batch_size", "init_batch_size") and ok_c and val == 1:
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=kln,
                            priority="P0",
                            code="LOCKED_EVAL_BS_ONE",
                            message=(
                                f"[A-CLASS ZERO-EXCEPTION] Hardcoded `{kw_name}=1` in `{cname}(...)` defeats "
                                "continuous batching (pragmas ignored); let `Celeris` / `EvalBatchClient` drive BS."
                            ),
                        )
                    )

        # UNJUSTIFIED_DOWNGRADE & UNAUTHORIZED_RESUME_DISABLE (P0)
        for kw_name, _vnode, ok_c, val, kln in eff_kws:
            if not ok_c:
                continue
            if (
                (kw_name == "perf_mode" and val == "eager")
                or (
                    kw_name
                    in (
                        "forbid_math_sdpa",
                        "auto_token_budget",
                        "use_paged_cache",
                        "enable_hot_eval_bs",
                        "hot_upshift",
                    )
                    and val is False
                )
            ):
                if not _has_pragma(lines, kln, _ALLOW_CELERIS_RE):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=kln,
                            priority="P0",
                            code="UNJUSTIFIED_DOWNGRADE",
                            message=(
                                f"Hardcoded downgrade `{kw_name}={val!r}` without `# celeris-allow: <reason>` justification."
                            ),
                        )
                    )
            if (
                (kw_name in ("item_resume", "partial_heartbeat") and val is False)
                or (kw_name == "no_resume" and val is True)
            ):
                if not _has_pragma(lines, kln, _ALLOW_NO_RESUME_RE):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=kln,
                            priority="P0",
                            code="UNAUTHORIZED_RESUME_DISABLE",
                            message=(
                                f"Disabling resume/heartbeat (`{kw_name}={val!r}`) requires explicit user approval "
                                "comment `# user-approved-no-resume: <reason>`."
                            ),
                        )
                    )

    # OOM_SWALLOWED_IN_EXCEPT (P0)
    oom_try_flagged = False
    if (
        isinstance(node, ast.Try)
        and (ctx.uses_ecosystem or ctx.imports_ml_gpu)
        and (ctx.uses_inference or ctx.is_gpu_helper)
        and not is_internal
        and not is_test
        and _try_body_may_run_gpu(node.body)
    ):
        has_explicit_oom_handler = any(
            (isinstance(h.type, ast.Name) and h.type.id == "OutOfMemoryError")
            or (isinstance(h.type, ast.Attribute) and h.type.attr == "OutOfMemoryError")
            or (
                isinstance(h.type, ast.Tuple)
                and any(
                    (isinstance(e, ast.Name) and e.id == "OutOfMemoryError")
                    or (isinstance(e, ast.Attribute) and e.attr == "OutOfMemoryError")
                    for e in h.type.elts
                )
            )
            for h in node.handlers
        )
        if not has_explicit_oom_handler:
            for handler in node.handlers:
                if not _handler_catches_oom(handler):
                    continue
                hln = getattr(handler, "lineno", 1)
                if _handler_reraises_oom(handler) or _has_pragma(lines, hln, _ALLOW_CELERIS_RE):
                    continue
                oom_try_flagged = True
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=hln,
                        priority="P0",
                        code="OOM_SWALLOWED_IN_EXCEPT",
                        message=(
                            "Broad `except Exception:` in GPU/eval script swallows `torch.OutOfMemoryError`, "
                            "defeating OOM recovery and risking silent partial/empty JSON! Re-raise OOM via "
                            "`if is_cuda_oom(exc): raise` or annotate `# celeris-allow: <reason>`."
                        ),
                    )
                )

    # STATIC_BATCH_LOOP (P0)
    if isinstance(node, ast.For) and ctx.uses_inference:
        it = node.iter
        if (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Name)
            and it.func.id == "range"
            and len(it.args) == 3
            and (
                _is_len_call(it.args[1])
                or (isinstance(it.args[1], ast.Name) and it.args[1].id in scope_len_vars)
            )
        ):
            ln = getattr(node, "lineno", 1)
            if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P0",
                        code="STATIC_BATCH_LOOP",
                        message=(
                            "Hand-written fixed-step `range(0, len(...), bs)` static batch loop is FORBIDDEN; "
                            "use `Celeris` / `TokenBudgetBatcher` / dynamic `while` + `EvalBatchClient.poll_batch()`."
                        ),
                    )
                )

    # RAW_AUTOREGRESSIVE_LOOP (P0, A-CLASS ZERO-EXCEPTION)
    if (
        (ctx.uses_ecosystem or (ctx.imports_ml_gpu and ctx.uses_inference))
        and not is_internal
        and not is_test
        and isinstance(node, (ast.While, ast.For))
    ):
        ln = getattr(node, "lineno", 1)
        loop_calls: set[str] = set()
        has_model_call = False
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                cn = _call_name(sub)
                loop_calls.add(cn)
                if cn.lower() in ctx.model_var_names and cn.lower() not in scope_celeris_vars:
                    has_model_call = True
        if (("forward_decode" in loop_calls) or has_model_call) and ({"argmax", "multinomial"} & loop_calls):
            findings.append(
                LintFinding(
                    path=path,
                    lineno=ln,
                    priority="P0",
                    code="RAW_AUTOREGRESSIVE_LOOP",
                    message=(
                        "[A-CLASS ZERO-EXCEPTION] Hand-rolled token-by-token decode loop (`forward_decode`/`model(...)` + "
                        "`argmax`/`multinomial`) bypasses `celeris.Celeris` (pragmas ignored)! Use `Celeris.generate()` "
                        "with native `attn_intervention=AttentionIntervention(...)` or `step_hook=` instead."
                    ),
                )
            )

    return oom_try_flagged


def check_engine_module(ctx: LintContext, findings: list[LintFinding]) -> None:
    """Module-level P0 checks: HARDCODED_VRAM_TIER, MISSING_VELARUN_INTEGRATION, MISSING_EVAL_BATCH_CLIENT, BYPASSED_VELARUN_SCHEDULER."""
    path = ctx.path
    lines = ctx.lines

    # HARDCODED_VRAM_TIER (P0, A-CLASS ZERO-EXCEPTION)
    if not ctx.is_internal and not ctx.is_test and (ctx.uses_ecosystem or ctx.imports_ml_gpu):
        lo_gb = float(LINT_CONFIG["vram_tier_min_gb"])
        hi_gb = float(LINT_CONFIG["vram_tier_max_gb"])

        def _has_vram_tier_ref(expr: ast.AST) -> str | None:
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Name) and sub.id.lower() in _VRAM_TIER_NAMES:
                    return sub.id
                if isinstance(sub, ast.Attribute) and sub.attr.lower() in _VRAM_TIER_NAMES:
                    return sub.attr
            return None

        for node in ast.walk(ctx.tree):
            if not isinstance(node, ast.Compare):
                continue
            if not any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops):
                continue
            vram_sym: str | None = None
            tier_num: float | None = None
            for side in (node.left, *node.comparators):
                if vram_sym is None:
                    vram_sym = _has_vram_tier_ref(side)
                if isinstance(side, ast.Constant) and isinstance(side.value, (int, float)) and not isinstance(side.value, bool):
                    fv = float(side.value)
                    if lo_gb <= fv <= hi_gb:
                        tier_num = fv
            if vram_sym is not None and tier_num is not None:
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=getattr(node, "lineno", 1),
                        priority="P0",
                        code="HARDCODED_VRAM_TIER",
                        message=(
                            f"[A-CLASS ZERO-EXCEPTION] Hardcoded GPU VRAM tier comparison (`{vram_sym}` vs `{tier_num:g}`) "
                            "embeds brittle card-specific branches (pragmas ignored)! Let `Celeris` continuous pool/chunk "
                            "sizing & OOM halving adapt automatically across 8G/24G/40G/80G/96G GPUs."
                        ),
                    )
                )

    # MISSING_VELARUN_INTEGRATION (P0)
    if (
        ctx.is_eval_script
        and ctx.imports_ml_gpu
        and (ctx.uses_inference or ctx.writes_json)
        and not ctx.imports_velarun
        and not ctx.is_internal
        and not ctx.is_test
        and not _has_file_pragma(lines, "MISSING_VELARUN_INTEGRATION")
    ):
        findings.append(
            LintFinding(
                path=path,
                lineno=1,
                priority="P0",
                code="MISSING_VELARUN_INTEGRATION",
                message=(
                    "GPU/LLM eval or probe script imports `torch`/`transformers` without `velarun`! "
                    "Wire `velarun.pipeline` (`run_resumable_eval` / `PartialHeartbeatThread` / `*.partial.jsonl`), "
                    "`velarun.worker` (`EvalBatchClient`, `is_cuda_oom`, `clear_cuda`, `atomic_write_json`), and `celeris`."
                ),
            )
        )

    # MISSING_EVAL_BATCH_CLIENT (P0)
    if (
        ctx.is_eval_script
        and ctx.uses_ecosystem
        and ctx.uses_inference
        and not ctx.is_internal
        and not ctx.is_test
        and not ctx.has_used_eval_batch_client
        and not _has_file_pragma(lines, "MISSING_EVAL_BATCH_CLIENT")
    ):
        dead_hint = (
            " (found unused/dead `EvalBatchClient(...)` variable never passed to `batch_ctl=` or `.poll_batch()`!)"
            if ctx.has_dead_eval_batch_client
            else ""
        )
        findings.append(
            LintFinding(
                path=path,
                lineno=1,
                priority="P0",
                code="MISSING_EVAL_BATCH_CLIENT",
                message=(
                    "Eval/stage inference script imports `velarun`/`celeris` without wiring `EvalBatchClient`"
                    f"{dead_hint}; wire `EvalBatchClient` + `velarun.Scheduler(EvalBatchPlugin)` for live hot-upshift."
                ),
            )
        )

    # BYPASSED_VELARUN_SCHEDULER (P0, A-CLASS ZERO-EXCEPTION)
    if (
        _LAUNCHER_FILENAME_RE.search(ctx.fname)
        and ctx.has_subprocess_exec
        and ctx.has_subprocess_worker_target
        and not ctx.has_sched_markers
        and not ctx.is_internal
        and not ctx.is_test
    ):
        findings.append(
            LintFinding(
                path=path,
                lineno=1,
                priority="P0",
                code="BYPASSED_VELARUN_SCHEDULER",
                message=(
                    "[A-CLASS ZERO-EXCEPTION] Launcher script invokes an eval/stage worker directly via subprocess "
                    "without `velarun.Scheduler` / `vr-par` (pragmas ignored)! Launch workers through `velarun.Scheduler`."
                ),
            )
        )
