"""AST scope analysis, constant propagation, CPU provenance tracking, and pragma helpers."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

from velarun.lint.config import (
    LINT_CONFIG,
    _ALLOW_FILE_RE,
    _BENIGN_TRY_CALLS,
    _BENIGN_TRY_OWNERS,
    _CLEANUP_METHOD_NAMES,
    _CUSOLVER_LINALG_FUNCS,
    _EVAL_FILENAME_TOKENS,
    _GPU_HELPER_FILENAME_RE,
    _INFER_AST_SYMBOLS,
    _METHOD_CYCLE_ATTR_PREFIXES,
    _METHOD_CYCLE_ATTR_SUFFIXES,
    _MODEL_OBJ_NAMES,
    _RESUME_AST_SYMBOLS,
    _SCHED_AST_SYMBOLS,
    _SPOOF_ENV_KEYS,
    _UNSET,
    _WORKER_TARGET_RE,
)


@dataclass
class LintContext:
    path: str
    lines: list[str]
    source: str
    tree: ast.Module
    fname: str
    imports_velarun: bool
    imports_celeris: bool
    imports_ml_gpu: bool
    uses_ecosystem: bool
    is_internal: bool
    is_test: bool
    is_eval_script: bool
    is_gpu_helper: bool
    uses_inference: bool
    writes_json: bool
    has_resume: bool
    has_sched_markers: bool
    has_subprocess_exec: bool
    has_subprocess_worker_target: bool
    model_var_names: set[str]
    has_declarative_celeris: bool
    has_used_eval_batch_client: bool
    has_dead_eval_batch_client: bool
    imported_names: set[str]
    uses_segmented_prefill: bool
    has_celeris_ctor: bool = False
    has_cusolver_attr: bool = False


def _has_pragma(lines: list[str], lineno: int, pattern: re.Pattern[str], *, whole_file: bool = False) -> bool:
    if whole_file:
        return any(pattern.search(ln) for ln in lines)
    for idx in (lineno - 1, lineno - 2):
        if 0 <= idx < len(lines) and pattern.search(lines[idx]):
            return True
    return False


def _has_file_pragma(lines: list[str], rule_code: str) -> bool:
    """Require explicit file-scoped header pragma `# velarun-allow-file:` / `# celeris-allow-file:` (first 20 lines)."""
    head_n = int(LINT_CONFIG["file_pragma_head_lines"])
    for ln in lines[:head_n]:
        m = _ALLOW_FILE_RE.search(ln)
        if m:
            codes_raw = m.group(1)
            if not codes_raw:
                return True
            allowed = {c.strip() for c in codes_raw.split(",") if c.strip()}
            if rule_code in allowed or "ALL" in allowed:
                return True
    return False


def _is_spoof_env_key(key: str) -> bool:
    return key in _SPOOF_ENV_KEYS or key.startswith("VR_SCHED_") or key.startswith("VR_EVAL_BS_")


def _const_val(node: ast.AST, env: dict[str, object] | None = None) -> tuple[bool, object]:
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)):
            return True, -node.operand.value
    if env is not None and isinstance(node, ast.Name) and node.id in env:
        val = env[node.id]
        if val is not _UNSET:
            return True, val
    if isinstance(node, ast.Dict):
        out: dict[str, object] = {}
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                return False, None
            ok_k, kv = _const_val(k_node, env)
            ok_v, vv = _const_val(v_node, env)
            if not (ok_k and ok_v and isinstance(kv, str)):
                return False, None
            out[kv] = vv
        return True, out
    return False, None


def _collect_scope_consts(stmts: Sequence[ast.stmt], parent_env: dict[str, object] | None = None) -> dict[str, object]:
    """Single-pass intra-procedural constant propagation for simple local/module bindings."""
    env: dict[str, object] = dict(parent_env) if parent_env else {}
    assigned_local: set[str] = set()

    def _bind(name: str, val_node: ast.AST | None) -> None:
        if val_node is None:
            env[name] = _UNSET
            assigned_local.add(name)
            return
        ok, val = _const_val(val_node, env)
        if name in assigned_local:
            if (not ok) or env.get(name) != val:
                env[name] = _UNSET
        else:
            env[name] = val if ok else _UNSET
            assigned_local.add(name)

    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    _bind(tgt.id, stmt.value)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            _bind(stmt.target.id, stmt.value)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            _bind(stmt.target.id, None)
    return env


def _iter_effective_keywords(call: ast.Call, env: dict[str, object]) -> list[tuple[str, ast.AST | None, bool, object, int]]:
    """Return `[(arg_name, value_node_or_none, is_const, const_val, lineno), ...]` including `**const_dict`."""
    ln_call = getattr(call, "lineno", 1)
    out: list[tuple[str, ast.AST | None, bool, object, int]] = []
    for kw in call.keywords:
        kln = getattr(kw, "lineno", ln_call)
        if kw.arg is not None:
            ok, val = _const_val(kw.value, env)
            out.append((kw.arg, kw.value, ok, val, kln))
        else:
            ok_d, dval = _const_val(kw.value, env)
            if ok_d and isinstance(dval, dict):
                for dk, dv in dval.items():
                    out.append((str(dk), None, True, dv, kln))
    return out


def _small_bs_cap_literal(
    vnode: ast.AST | None,
    cur_env: dict[str, object],
    *,
    upper: int | None = None,
) -> int | None:
    """Detect hardcoded small BS cap literals (`2 <= c <= upper`) or `min(16, ...)` / `max(16, ...)` expressions."""
    if vnode is None:
        return None
    lim = int(LINT_CONFIG["small_bs_cap_upper"]) if upper is None else int(upper)
    ok_v, val_v = _const_val(vnode, cur_env)
    if ok_v and isinstance(val_v, int) and not isinstance(val_v, bool) and 2 <= val_v <= lim:
        return int(val_v)
    if isinstance(vnode, ast.Call) and _call_name(vnode) in ("min", "max"):
        for arg in vnode.args:
            hit = _small_bs_cap_literal(arg, cur_env, upper=lim)
            if hit is not None:
                return hit
    return None


def _is_single_item_expr(expr: ast.AST, env: dict[str, object]) -> bool:
    """Return True if `expr` is a 1-element list/tuple literal `[x]` or 1-element slice `xs[i:i+1]`."""
    if isinstance(expr, (ast.List, ast.Tuple)) and len(expr.elts) == 1:
        return not isinstance(expr.elts[0], ast.Starred)
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        sl = expr.slice
        if sl.step is not None:
            ok_st, st_v = _const_val(sl.step, env)
            if not (ok_st and st_v == 1):
                return False
        lo = sl.lower
        hi = sl.upper
        if lo is None and hi is not None:
            ok_hi, hi_v = _const_val(hi, env)
            return bool(ok_hi and hi_v == 1)
        if lo is not None and hi is not None:
            ok_lo, lo_v = _const_val(lo, env)
            ok_hi, hi_v = _const_val(hi, env)
            if ok_lo and ok_hi and isinstance(lo_v, int) and isinstance(hi_v, int):
                return (hi_v - lo_v) == 1
            if isinstance(lo, ast.Name) and isinstance(hi, ast.BinOp) and isinstance(hi.op, ast.Add):
                left, right = hi.left, hi.right
                if isinstance(left, ast.Name) and left.id == lo.id:
                    ok_r, rv = _const_val(right, env)
                    return bool(ok_r and rv == 1)
                if isinstance(right, ast.Name) and right.id == lo.id:
                    ok_l, lv = _const_val(left, env)
                    return bool(ok_l and lv == 1)
    return False


def _root_attr_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _is_len_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len"


def _try_body_may_run_gpu(body: Sequence[ast.stmt]) -> bool:
    """Return True if a `try:` block executes calls beyond pure imports / stdlib file/json housekeeping."""
    has_non_import = any(not isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)) for stmt in body)
    if not has_non_import:
        return False
    for stmt in body:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
                return True
            if isinstance(sub, ast.Call):
                cn = _call_name(sub)
                owner = _root_attr_name(sub.func.value).lower() if isinstance(sub.func, ast.Attribute) else ""
                if owner in _BENIGN_TRY_OWNERS or cn in _BENIGN_TRY_CALLS:
                    continue
                return True
    return False


def _handler_catches_oom(handler: ast.ExceptHandler) -> bool:
    """Return True if `handler` catches broad `Exception`/`BaseException`/bare `except:` (which swallows CUDA OOM)."""
    if handler.type is None:
        return True
    if isinstance(handler.type, ast.Name):
        return handler.type.id in ("Exception", "BaseException")
    if isinstance(handler.type, ast.Tuple):
        for elt in handler.type.elts:
            if isinstance(elt, ast.Name) and elt.id in ("Exception", "BaseException"):
                return True
    return False


def _handler_reraises_oom(handler: ast.ExceptHandler) -> bool:
    """Return True if an `except Exception:` block re-raises (either unconditionally or on OOM check)."""
    has_raise = False
    has_bare_raise = False
    mentions_oom = False
    for sub in ast.walk(handler):
        if isinstance(sub, ast.Raise):
            has_raise = True
            if sub.exc is None:
                has_bare_raise = True
        elif isinstance(sub, ast.Name) and sub.id in ("is_cuda_oom", "OutOfMemoryError"):
            mentions_oom = True
        elif isinstance(sub, ast.Attribute) and sub.attr in ("is_cuda_oom", "OutOfMemoryError"):
            mentions_oom = True
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            low = sub.value.lower()
            if "out of memory" in low or "cuda oom" in low:
                mentions_oom = True
    if has_bare_raise:
        return True
    return bool(has_raise and mentions_oom)


def _is_silent_swallow_handler_body(body: Sequence[ast.stmt]) -> bool:
    """Return True if an `except` handler body ONLY swallows the error (`pass`/`continue`/literal return)."""
    if not body:
        return True
    for st in body:
        if isinstance(st, (ast.Pass, ast.Continue, ast.Break)):
            continue
        if isinstance(st, ast.Return):
            v = st.value
            if v is None or isinstance(v, ast.Constant):
                continue
            if isinstance(v, (ast.Tuple, ast.List, ast.Set)) and all(isinstance(e, ast.Constant) for e in v.elts):
                continue
            if isinstance(v, ast.Dict) and all(
                isinstance(k, ast.Constant) and isinstance(vv, ast.Constant)
                for k, vv in zip(v.keys, v.values)
                if k is not None
            ):
                continue
            return False
        return False
    return True


def _is_cleanup_only_try_body(body: Sequence[ast.stmt]) -> bool:
    """Return True if `try:` body only performs trivial cleanup/teardown calls (`close`/`unlink`/`remove`/`setattr`)."""
    if not body or len(body) > 3:
        return False
    for st in body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
            fn = st.value.func
            if isinstance(fn, ast.Attribute) and fn.attr in _CLEANUP_METHOD_NAMES:
                continue
            if isinstance(fn, ast.Name) and fn.id in ("setattr", "delattr", "print"):
                continue
            return False
        if isinstance(st, (ast.Delete, ast.Pass)):
            continue
        return False
    return True


def _iter_scope_stmts(stmts: Sequence[ast.stmt]) -> Iterable[ast.stmt]:
    """Yield statements within the current function/module scope without entering nested defs/classes."""
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield stmt
        for field_name in ("body", "orelse", "finalbody"):
            sub = getattr(stmt, field_name, None)
            if isinstance(sub, list) and sub and isinstance(sub[0], ast.stmt):
                yield from _iter_scope_stmts(sub)
        if isinstance(stmt, ast.Try):
            for h in stmt.handlers:
                yield from _iter_scope_stmts(h.body)
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield from _iter_scope_stmts(case.body)


def _iter_scope_exprs(node: ast.AST) -> Iterable[ast.AST]:
    """Walk expressions inside a single statement without descending into nested statements or defs/classes."""
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        yield cur
        children = [ch for ch in ast.iter_child_nodes(cur) if not isinstance(ch, ast.stmt)]
        if children:
            stack.extend(reversed(children))


def _func_param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    names = [a.arg for a in fn.args.posonlyargs] + [a.arg for a in fn.args.args]
    if fn.args.vararg is not None:
        names.append(fn.args.vararg.arg)
    names.extend(a.arg for a in fn.args.kwonlyargs)
    if fn.args.kwarg is not None:
        names.append(fn.args.kwarg.arg)
    return names


def _collect_scope_celeris_vars(
    stmts: Sequence[ast.stmt],
    parent_vars: set[str] | None = None,
    shadowed_params: Sequence[str] = (),
    *,
    scope_stmts: Sequence[ast.stmt] | None = None,
) -> set[str]:
    """Collect variables bound to Celeris/ContinuousBatchDecoder within the current function/module scope only."""
    out = set(parent_vars) if parent_vars else set()
    for p in shadowed_params:
        out.discard(p.lower())
    iter_s = scope_stmts if scope_stmts is not None else _iter_scope_stmts(stmts)
    for stmt in iter_s:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            cn = _call_name(stmt.value)
            if cn in ("Celeris", "InferenceEngine", "ContinuousBatchDecoder"):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        out.add(tgt.id.lower())
            elif cn == "from_pretrained":
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        out.discard(tgt.id.lower())
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and isinstance(stmt.value, ast.Call):
            cn = _call_name(stmt.value)
            if cn in ("Celeris", "InferenceEngine", "ContinuousBatchDecoder"):
                out.add(stmt.target.id.lower())
            elif cn == "from_pretrained":
                out.discard(stmt.target.id.lower())
        elif isinstance(stmt, ast.With):
            for item in stmt.items:
                if isinstance(item.context_expr, ast.Call) and _call_name(item.context_expr) in (
                    "Celeris", "InferenceEngine", "ContinuousBatchDecoder",
                ):
                    if isinstance(item.optional_vars, ast.Name):
                        out.add(item.optional_vars.id.lower())
    return out


def _collect_scope_len_vars(
    stmts: Sequence[ast.stmt],
    parent_vars: set[str] | None = None,
    shadowed_params: Sequence[str] = (),
    *,
    scope_stmts: Sequence[ast.stmt] | None = None,
) -> set[str]:
    """Track variables bound to `len(...)` within the current scope (catches `n = len(items); range(0, n, bs)`)."""
    out = set(parent_vars) if parent_vars else set()
    for p in shadowed_params:
        out.discard(p)
    iter_s = scope_stmts if scope_stmts is not None else _iter_scope_stmts(stmts)
    for stmt in iter_s:
        if isinstance(stmt, ast.Assign):
            is_len = _is_len_call(stmt.value)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    if is_len:
                        out.add(tgt.id)
                    else:
                        out.discard(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.value is not None and _is_len_call(stmt.value):
                out.add(stmt.target.id)
            else:
                out.discard(stmt.target.id)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            out.discard(stmt.target.id)
    return out


def _expr_has_cpu_transfer(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            attr = sub.func.attr
            if attr in ("cpu", "numpy"):
                return True
            if attr == "to":
                for arg in sub.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.lower() == "cpu":
                        return True
                for kw in sub.keywords:
                    if kw.arg == "device" and isinstance(kw.value, ast.Constant) and str(kw.value.value).lower() == "cpu":
                        return True
            if attr in ("tensor", "zeros", "ones", "empty", "randn", "rand", "eye"):
                for kw in sub.keywords:
                    if kw.arg == "device" and isinstance(kw.value, ast.Constant) and str(kw.value.value).lower() == "cpu":
                        return True
    return False


def _expr_has_cuda_transfer(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            attr = sub.func.attr
            if attr == "cuda":
                return True
            if attr == "to":
                for arg in sub.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.lower().startswith("cuda"):
                        return True
                for kw in sub.keywords:
                    if kw.arg == "device" and isinstance(kw.value, ast.Constant) and str(kw.value.value).lower().startswith("cuda"):
                        return True
    return False


def _base_var_name(node: ast.AST) -> str:
    cur = node
    for _ in range(16):
        if isinstance(cur, ast.Name):
            return cur.id
        if isinstance(cur, ast.Subscript):
            cur = cur.value
            continue
        if isinstance(cur, ast.Attribute):
            cur = cur.value
            continue
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
            cur = cur.func.value
            continue
        break
    return ""


def _scan_device_transfer(node: ast.AST) -> int:
    """Single-pass AST scan returning -1 if CUDA transfer present, +1 if CPU transfer present, else 0."""
    has_cpu = False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            attr = sub.func.attr
            if attr == "cuda":
                return -1
            if attr in ("cpu", "numpy"):
                has_cpu = True
            elif attr == "to":
                for arg in sub.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        low = arg.value.lower()
                        if low.startswith("cuda"):
                            return -1
                        if low == "cpu":
                            has_cpu = True
                for kw in sub.keywords:
                    if kw.arg == "device" and isinstance(kw.value, ast.Constant):
                        low = str(kw.value.value).lower()
                        if low.startswith("cuda"):
                            return -1
                        if low == "cpu":
                            has_cpu = True
            elif attr in ("tensor", "zeros", "ones", "empty", "randn", "rand", "eye"):
                for kw in sub.keywords:
                    if kw.arg == "device" and isinstance(kw.value, ast.Constant) and str(kw.value.value).lower() == "cpu":
                        has_cpu = True
    return 1 if has_cpu else 0


_CPU_PRESERVING_METHODS = frozenset(
    (
        "get", "values", "items", "float", "double", "half", "bfloat16", "detach",
        "clone", "contiguous", "transpose", "permute", "reshape", "view", "squeeze",
        "unsqueeze", "clamp", "clamp_min", "clamp_max", "flip",
    )
)


def _expr_refs_cpu_var(node: ast.AST, cpu_vars: set[str]) -> bool:
    """O(expr_size) check whether an expression without device transfers derives from `cpu_vars`."""
    if not cpu_vars:
        return False
    base = _base_var_name(node)
    if base and base in cpu_vars:
        return True
    if isinstance(node, ast.UnaryOp):
        return _expr_refs_cpu_var(node.operand, cpu_vars)
    if isinstance(node, ast.BinOp):
        return _expr_refs_cpu_var(node.left, cpu_vars) or _expr_refs_cpu_var(node.right, cpu_vars)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in _CPU_PRESERVING_METHODS:
            return _expr_refs_cpu_var(node.func.value, cpu_vars)
    return False


def _expr_is_cpu(node: ast.AST, cpu_vars: set[str]) -> bool:
    if isinstance(node, ast.Constant):
        return False
    if isinstance(node, ast.Name):
        return node.id in cpu_vars
    dev_sig = _scan_device_transfer(node)
    if dev_sig < 0:
        return False
    if dev_sig > 0:
        return True
    return _expr_refs_cpu_var(node, cpu_vars)


def _collect_scope_cpu_vars(
    stmts: Sequence[ast.stmt],
    parent_cpu_vars: set[str] | None = None,
    cpu_returning_fns: dict[str, set[int]] | None = None,
    shadowed_params: Sequence[str] = (),
    *,
    scope_stmts: Sequence[ast.stmt] | None = None,
) -> set[str]:
    """Track variables proven to hold CPU tensors/containers in the current scope."""
    cpu_vars = set(parent_cpu_vars) if parent_cpu_vars else set()
    for p in shadowed_params:
        cpu_vars.discard(p)
    fn_ret = cpu_returning_fns or {}
    sub_assign_cpu: dict[str, bool] = {}

    iter_s = scope_stmts if scope_stmts is not None else _iter_scope_stmts(stmts)
    for stmt in iter_s:
        if isinstance(stmt, ast.Assign):
            val = stmt.value
            if isinstance(val, ast.Call):
                fn_nm = _call_name(val)
                ret_idxs = fn_ret.get(fn_nm)
                if ret_idxs:
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name) and -1 in ret_idxs:
                            cpu_vars.add(tgt.id)
                        elif isinstance(tgt, (ast.Tuple, ast.List)):
                            for idx_e, elt in enumerate(tgt.elts):
                                if isinstance(elt, ast.Name) and idx_e in ret_idxs:
                                    cpu_vars.add(elt.id)
                    continue
            is_cpu = _expr_is_cpu(val, cpu_vars)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    if is_cpu:
                        cpu_vars.add(tgt.id)
                    elif not (isinstance(val, (ast.Dict, ast.List)) and not (val.keys if isinstance(val, ast.Dict) else val.elts)):
                        cpu_vars.discard(tgt.id)
                elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                    dname = tgt.value.id
                    prev_ok = sub_assign_cpu.get(dname, True)
                    sub_assign_cpu[dname] = prev_ok and is_cpu
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            if _expr_is_cpu(stmt.value, cpu_vars):
                cpu_vars.add(stmt.target.id)
    for dname, all_cpu in sub_assign_cpu.items():
        if all_cpu:
            cpu_vars.add(dname)
    return cpu_vars


def _analyze_module_cpu_provenance(tree: ast.Module) -> tuple[dict[str, set[int]], dict[str, set[str]]]:
    """Compute intra-module CPU-returning functions and parameters proven CPU at all module call sites."""
    fn_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_defs[node.name] = node
    if not fn_defs:
        return {}, {}

    fn_scope_stmts: dict[str, list[ast.stmt]] = {}
    fn_init_cpu: dict[str, set[str]] = {}
    cpu_returning_fns: dict[str, set[int]] = {}
    for fn_name, fn in fn_defs.items():
        s_list = list(_iter_scope_stmts(fn.body))
        fn_scope_stmts[fn_name] = s_list
        c_vars = _collect_scope_cpu_vars(fn.body, set(), {}, scope_stmts=s_list)
        fn_init_cpu[fn_name] = c_vars
        ret_sets: list[set[int]] = []
        for stmt in s_list:
            if isinstance(stmt, ast.Return) and stmt.value is not None:
                cur_set: set[int] = set()
                if isinstance(stmt.value, ast.Tuple):
                    for i, elt in enumerate(stmt.value.elts):
                        if _expr_is_cpu(elt, c_vars):
                            cur_set.add(i)
                elif _expr_is_cpu(stmt.value, c_vars):
                    cur_set.add(-1)
                ret_sets.append(cur_set)
        if ret_sets:
            common = set.intersection(*ret_sets)
            if common:
                cpu_returning_fns[fn_name] = common

    call_param_status: dict[str, dict[str, list[bool]]] = {}
    fn_pos_params: dict[str, list[str]] = {
        nm: [a.arg for a in fn.args.posonlyargs] + [a.arg for a in fn.args.args]
        for nm, fn in fn_defs.items()
    }

    def _scan_calls(s_list: Sequence[ast.stmt], c_vars: set[str]) -> None:
        for stmt in s_list:
            for sub in _iter_scope_exprs(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in fn_defs:
                    callee_nm = sub.func.id
                    pos_params = fn_pos_params[callee_nm]
                    rec = call_param_status.setdefault(callee_nm, {})
                    for i, arg in enumerate(sub.args):
                        if i < len(pos_params):
                            rec.setdefault(pos_params[i], []).append(_expr_is_cpu(arg, c_vars))
                    for kw in sub.keywords:
                        if kw.arg is not None:
                            rec.setdefault(kw.arg, []).append(_expr_is_cpu(kw.value, c_vars))

    mod_stmts = list(_iter_scope_stmts(tree.body))
    mod_cpu = _collect_scope_cpu_vars(tree.body, set(), cpu_returning_fns, scope_stmts=mod_stmts)
    _scan_calls(mod_stmts, mod_cpu)
    need_recollect = bool(mod_cpu or cpu_returning_fns)
    for fn_name, fn in fn_defs.items():
        s_list = fn_scope_stmts[fn_name]
        if need_recollect:
            fn_cpu = _collect_scope_cpu_vars(
                fn.body, mod_cpu, cpu_returning_fns, _func_param_names(fn), scope_stmts=s_list
            )
        else:
            fn_cpu = fn_init_cpu[fn_name]
        _scan_calls(s_list, fn_cpu)

    fn_cpu_params: dict[str, set[str]] = {}
    for fn_name, param_map in call_param_status.items():
        proven = {p for p, flags in param_map.items() if flags and all(flags)}
        if proven:
            fn_cpu_params[fn_name] = proven
    return cpu_returning_fns, fn_cpu_params


def _iter_direct_returned_nodes(expr: ast.AST) -> Iterable[ast.AST]:
    """Yield `expr` and direct elements inside Tuple/List/Set/Dict literals (not method-call receivers)."""
    yield expr
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        for elt in expr.elts:
            yield from _iter_direct_returned_nodes(elt)
    elif isinstance(expr, ast.Dict):
        for v in expr.values:
            yield from _iter_direct_returned_nodes(v)


def _collect_imported_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
    return names


def _looks_like_bound_method_attr(attr: str) -> bool:
    if not attr or attr.startswith("__"):
        return False
    return attr.startswith(_METHOD_CYCLE_ATTR_PREFIXES) or attr.endswith(_METHOD_CYCLE_ATTR_SUFFIXES)


def _is_test_path(path: Path) -> bool:
    parts = {p.lower() for p in path.parts}
    name = path.name.lower()
    return ("tests" in parts) or ("test" in parts) or name.startswith("test_") or name.endswith("_test.py")


def _is_internal_lib_path(path: Path) -> bool:
    norm = path.as_posix().lower()
    return ("/src/velarun/" in norm) or ("/src/celeris/" in norm)


def _imports_pkg(tree: ast.AST, pkg: str) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == pkg or alias.name.startswith(pkg + "."):
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == pkg or node.module.startswith(pkg + "."):
                return True
    return False


def _inspect_ast_markers(tree: ast.Module) -> dict[str, Any]:
    """Single-pass pure-AST detection of imports, inference, JSON writing, resume, scheduler, and EvalBatchClient."""
    imports_velarun = False
    imports_celeris = False
    imports_ml_gpu = False
    imported_names: set[str] = set()
    uses_inference = False
    writes_json = False
    has_resume = False
    has_sched_markers = False
    has_subprocess_exec = False
    has_subprocess_worker_target = False
    model_var_names: set[str] = set(_MODEL_OBJ_NAMES)
    celeris_var_names: set[str] = set()
    eval_ctl_assigned_vars: set[str] = set()
    eval_ctl_inline_used = False
    eval_ctl_call_count = 0
    eval_ctl_used_vars: set[str] = set()
    uses_celeris_resumable_helper = False
    has_declarative_celeris = False
    has_celeris_ctor = False
    has_cusolver_attr = False

    stack: list[tuple[ast.AST, ast.AST | None]] = [(tree, None)]
    while stack:
        node, par = stack.pop()
        for ch in ast.iter_child_nodes(node):
            stack.append((ch, node))

        if isinstance(node, ast.Import):
            for alias in node.names:
                aname = alias.name
                imported_names.add(alias.asname or aname.split(".", 1)[0])
                if aname == "velarun" or aname.startswith("velarun."):
                    imports_velarun = True
                    if aname == "velarun.scheduler" or aname.startswith("velarun.scheduler."):
                        has_sched_markers = True
                elif aname == "celeris" or aname.startswith("celeris."):
                    imports_celeris = True
                elif aname in ("torch", "transformers") or aname.startswith(("torch.", "transformers.")):
                    imports_ml_gpu = True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "velarun" or mod.startswith("velarun."):
                imports_velarun = True
                if mod == "velarun.scheduler" or mod.startswith("velarun.scheduler."):
                    has_sched_markers = True
            elif mod == "celeris" or mod.startswith("celeris."):
                imports_celeris = True
            elif mod in ("torch", "transformers") or mod.startswith(("torch.", "transformers.")):
                imports_ml_gpu = True
            for alias in node.names:
                nm = alias.name
                if nm != "*":
                    imported_names.add(alias.asname or nm)
                if nm in _SCHED_AST_SYMBOLS:
                    has_sched_markers = True
                if nm in _RESUME_AST_SYMBOLS:
                    has_resume = True
                if nm in _INFER_AST_SYMBOLS:
                    uses_inference = True
                if nm == "run_celeris_resumable_eval":
                    uses_celeris_resumable_helper = True

        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            cn = _call_name(node.value)
            if cn == "from_pretrained":
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        model_var_names.add(tgt.id.lower())
            elif cn in ("Celeris", "InferenceEngine", "ContinuousBatchDecoder"):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        celeris_var_names.add(tgt.id.lower())
            elif cn == "EvalBatchClient":
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        eval_ctl_assigned_vars.add(tgt.id)
                    elif isinstance(tgt, ast.Attribute):
                        eval_ctl_assigned_vars.add(tgt.attr)

        elif isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.context_expr, ast.Call) and _call_name(item.context_expr) in (
                    "Celeris", "InferenceEngine", "ContinuousBatchDecoder",
                ):
                    if isinstance(item.optional_vars, ast.Name):
                        celeris_var_names.add(item.optional_vars.id.lower())

        elif isinstance(node, ast.Call):
            cn = _call_name(node)
            if cn in _INFER_AST_SYMBOLS or cn == "generate":
                uses_inference = True
            if cn in _MODEL_OBJ_NAMES and isinstance(node.func, ast.Name):
                uses_inference = True
            if any(kw.arg == "logits_to_keep" for kw in node.keywords):
                uses_inference = True
            if cn in _RESUME_AST_SYMBOLS:
                has_resume = True
            if cn == "run_celeris_resumable_eval":
                uses_celeris_resumable_helper = True
            if cn in _SCHED_AST_SYMBOLS:
                has_sched_markers = True
            if cn == "atomic_write_json":
                writes_json = True
            elif cn in ("dump", "dumps") and isinstance(node.func, ast.Attribute):
                if _root_attr_name(node.func.value).lower() == "json":
                    writes_json = True

            if cn in ("Celeris", "InferenceEngine"):
                has_celeris_ctor = True
                explicit_dis = any(
                    kw.arg == "batch_ctl" and isinstance(kw.value, ast.Constant) and kw.value.value in (None, False, "none")
                    for kw in node.keywords
                )
                if not explicit_dis:
                    has_declarative_celeris = True
            if cn == "EvalBatchClient":
                eval_ctl_call_count += 1
                if not isinstance(par, (ast.Assign, ast.AnnAssign, ast.Expr)):
                    eval_ctl_inline_used = True

            if cn in ("poll_batch", "handle_batch_oom", "record_step") and isinstance(node.func, ast.Attribute):
                eval_ctl_used_vars.add(_root_attr_name(node.func.value))
            for kw in node.keywords:
                if kw.arg == "batch_ctl":
                    eval_ctl_used_vars.add(_root_attr_name(kw.value))
            if cn not in ("print", "repr", "str", "type", "id", "isinstance"):
                for arg in node.args:
                    if isinstance(arg, ast.Name):
                        eval_ctl_used_vars.add(arg.id)
                    elif isinstance(arg, ast.Attribute):
                        eval_ctl_used_vars.add(arg.attr)

            if cn in ("Popen", "run", "call", "check_call", "check_output", "system"):
                owner = _root_attr_name(node.func.value).lower() if isinstance(node.func, ast.Attribute) else ""
                if owner in ("subprocess", "os"):
                    has_subprocess_exec = True
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            if "vr-par" in sub.value or "velarun.scheduler" in sub.value:
                                has_sched_markers = True
                            if _WORKER_TARGET_RE.search(sub.value):
                                has_subprocess_worker_target = True

        elif isinstance(node, ast.Attribute):
            if node.attr in _CUSOLVER_LINALG_FUNCS:
                has_cusolver_attr = True
        elif isinstance(node, ast.Return) and node.value is not None:
            if isinstance(node.value, ast.Name):
                eval_ctl_used_vars.add(node.value.id)
            elif isinstance(node.value, ast.Attribute):
                eval_ctl_used_vars.add(node.value.attr)

    has_used_eval_batch_client = (
        uses_celeris_resumable_helper
        or has_declarative_celeris
        or eval_ctl_inline_used
        or bool(eval_ctl_assigned_vars & eval_ctl_used_vars)
    )
    has_dead_eval_batch_client = (eval_ctl_call_count > 0) and (
        not (eval_ctl_inline_used or bool(eval_ctl_assigned_vars & eval_ctl_used_vars))
    )

    return {
        "imports_velarun": imports_velarun,
        "imports_celeris": imports_celeris,
        "imports_ml_gpu": imports_ml_gpu,
        "imported_names": imported_names,
        "uses_inference": uses_inference,
        "writes_json": writes_json,
        "has_resume": has_resume,
        "has_sched_markers": has_sched_markers,
        "has_subprocess_exec": has_subprocess_exec,
        "has_subprocess_worker_target": has_subprocess_worker_target,
        "model_var_names": model_var_names,
        "celeris_var_names": celeris_var_names,
        "has_declarative_celeris": has_declarative_celeris,
        "has_celeris_ctor": has_celeris_ctor,
        "has_cusolver_attr": has_cusolver_attr,
        "has_used_eval_batch_client": has_used_eval_batch_client,
        "has_dead_eval_batch_client": has_dead_eval_batch_client,
    }


def build_lint_context(source: str, tree: ast.Module, *, path: str) -> LintContext:
    p_obj = Path(path)
    lines = source.splitlines()
    markers = _inspect_ast_markers(tree)
    imports_velarun = bool(markers["imports_velarun"])
    imports_celeris = bool(markers["imports_celeris"])
    imports_ml_gpu = bool(markers["imports_ml_gpu"])
    fname = p_obj.name.lower()
    is_eval_script = any(tok in fname for tok in _EVAL_FILENAME_TOKENS)
    return LintContext(
        path=path,
        lines=lines,
        source=source,
        tree=tree,
        fname=fname,
        imports_velarun=imports_velarun,
        imports_celeris=imports_celeris,
        imports_ml_gpu=imports_ml_gpu,
        uses_ecosystem=imports_velarun or imports_celeris,
        is_internal=_is_internal_lib_path(p_obj),
        is_test=_is_test_path(p_obj),
        is_eval_script=is_eval_script,
        is_gpu_helper=is_eval_script or bool(_GPU_HELPER_FILENAME_RE.search(fname)),
        uses_inference=bool(markers["uses_inference"]),
        writes_json=bool(markers["writes_json"]),
        has_resume=bool(markers["has_resume"]),
        has_sched_markers=bool(markers["has_sched_markers"]),
        has_subprocess_exec=bool(markers["has_subprocess_exec"]),
        has_subprocess_worker_target=bool(markers["has_subprocess_worker_target"]),
        model_var_names=markers["model_var_names"],
        has_declarative_celeris=bool(markers.get("has_declarative_celeris", False)),
        has_used_eval_batch_client=bool(markers["has_used_eval_batch_client"]),
        has_dead_eval_batch_client=bool(markers["has_dead_eval_batch_client"]),
        imported_names=markers["imported_names"],
        uses_segmented_prefill="SegmentedPrefillRunner" in source,
        has_celeris_ctor=bool(markers["has_celeris_ctor"]),
        has_cusolver_attr=bool(markers["has_cusolver_attr"]),
    )
