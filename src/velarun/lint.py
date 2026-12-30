#!/usr/bin/env python3
"""Strict static anti-bypass linter (`vr-lint`) enforcing Celeris + VelaRun zero-bypass rules.

Once a codebase imports `velarun` or `celeris`, `vr-lint` enforces 100% genuine usage and flags
every shortcut as P0 (hard failure):
  - `BYPASS_CELERIS_GENERATE` (P0): raw `model.generate(...)` or `getattr(model, "generate")(...)`
  - `UNJUSTIFIED_DOWNGRADE` (P0): `perf_mode="eager"`, `forbid_math_sdpa=False`, `auto_token_budget=False`,
    `use_paged_cache=False`, `enable_hot_eval_bs=False`, `hot_upshift=False` (incl. constant indirection & `**kw`)
  - `LOCKED_EVAL_BS_ONE` (P0): `EvalBatchClient(..., max_batch_size=1)`, `poll_batch(..., cap=1)`,
    `OomBackoffController(..., max_batch_size=1)`, `generate(..., batch_size=1)`, `run(..., init_batch_size=1)`
  - `SERIAL_SINGLE_ITEM_DECODE` (P0): `for`/`while` calling `.generate([x])` / `.run([x])` with 1 item/slice
  - `OOM_SWALLOWED_IN_EXCEPT` (P0): broad `except Exception:` in a GPU/eval script that swallows OOM
  - `RAW_AUTOREGRESSIVE_LOOP` (P0): hand-rolled token-by-token `while`/`for` decode loop calling
    `forward_decode` + `argmax`/`multinomial` inside a `celeris`/`velarun` codebase
  - `STATIC_BATCH_LOOP` (P0): fixed-step `for i in range(0, len(...), bs):` in inference files
  - `MISSING_BATCH_CTL_WIRE` (P0): calling `Celeris(...)` / `ContinuousBatchDecoder(...)` in a
    `velarun`-importing file without passing `batch_ctl=`
  - `MISSING_EVAL_BATCH_CLIENT` (P0): eval/stage/runner inference script importing `velarun`/`celeris`
    without wiring an active `EvalBatchClient` (dead unused instances are rejected!)
  - `BYPASSED_VELARUN_SCHEDULER` (P0): Python launcher or `.sh` script directly invoking an eval/stage
    worker via `subprocess` / shell instead of `velarun.Scheduler` / `vr-par`
  - `BYPASS_STRICT_GUARD` (P0): non-test code invoking `allow_reference_generate`, spoofing
    `VR_EVAL_BS_*` / `VR_SCHED_*` (via `os.environ[...]`, `update`, `setdefault`, `putenv`), or patching guards
  - `PREFILL_FULL_VOCAB_LOGITS` (P1): calling `model(input_ids, ...)` / `ctx.model(...)` / `model.forward(...)` without `logits_to_keep=`
  - `DISCARDED_POLL_BATCH_RESULT` (P0): bare `ctl.poll_batch(...)` statement discarding returned batch size
  - `GPU_SMALL_BATCH_CUSOLVER` (P1): `torch.linalg.{svd,svdvals,eigh,eigvalsh}` on non-`.cpu()` tensor inside loops
  - `FRAGILE_CACHE_ATTR_ACCESS` (P1): direct `cache.layers[...].recurrent_states`/`conv_states` or `isinstance(..., DynamicCache)`
  - `UNCLOSED_CELERIS_ENGINE` (P1): `Celeris(...)` instantiated outside `with` without `.close()` in scope
  - `BOUND_METHOD_CYCLE_RESTORE` (P1): `finally:` restoring `obj.method = orig` from `getattr(obj, "method")` (creates self-ref cycle leaking GPU caches!)
  - `UNBOUNDED_CPU_TENSOR_CACHE` (P1): `HybridPrefixCache(max_cpu_mb=0/>8192)` or CPU cache cloning into a dict without byte-budget eviction
  - `UNMANAGED_RESIDENT_ENGINE` (P1): `preloaded.get("engine")` alongside `Celeris(...)` instead of `ctx.get_or_create_engine(...)` / `resident_extras["celeris_engine"]`
  - `RAW_RESIDENT_EXTRAS_PLUMBING` (P1): raw `preloaded.get("resident_extras")` / `preloaded["resident_extras"]` dict unpacking instead of strongly-typed `ResidentModelContext`
  - `DUPLICATED_MODEL_CONFIG_GUESS` (P1): hand-rolled `getattr(cfg, "mamba_n_heads"|"mamba_num_heads"|"ssm_state_size"|...)` in user code instead of `celeris.inspect_model_geometry(model)` / `adapter.geometry`
  - `BROAD_EXCEPT_SWALLOWS_CODE_BUGS` (P1): silent `except Exception: pass / return <default>` on non-trivial blocks hiding `ImportError`/`AttributeError`/`KeyError`/`TypeError`
  - `UNAUTHORIZED_RESUME_DISABLE` (P0) & `MISSING_ITEM_RESUME` (P1)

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
from typing import Any, Iterable, Sequence

from velarun.logging import term

_ALLOW_CELERIS_RE = re.compile(r"#\s*(?:celeris|velarun|vr-lint)-allow\s*:\s*(\S.+)")
_ALLOW_FILE_RE = re.compile(r"#\s*(?:celeris|velarun|vr-lint)-allow-file(?:\[([A-Za-z0-9_,\s-]+)\])?\s*:\s*(\S.+)")
_ALLOW_NO_RESUME_RE = re.compile(r"#\s*user-approved-no-resume\s*:\s*(\S.+)")

_MODEL_OBJ_NAMES = frozenset({
    "model", "llm", "vlm", "base_model", "hf_model", "causal_lm", "net", "m",
    "backbone", "qwen", "lm", "policy_model", "ref_model", "audio_lm", "speech_lm",
})
_NON_LLM_SCORER_OWNERS = frozenset({
    "whisper", "whisper_model", "asr", "asr_model", "stt", "transcriber",
    "wavlm", "ecapa", "codec", "vocoder", "wavtokenizer",
})
_NON_DECODE_RUN_OWNERS = frozenset({
    "subprocess", "os", "asyncio", "pytest", "sched", "scheduler",
    "runner", "pipe", "pipeline", "re", "threading", "pool", "loop", "cli",
})
_EVAL_FILENAME_TOKENS = ("eval", "bench", "probe", "infer", "run_", "stage_a", "stage_b", "runner", "arena")
_GPU_HELPER_FILENAME_RE = re.compile(
    r"(?:^resident_worker\.py$|^common_.*\.py$|.*_interventions\.py$)",
    re.IGNORECASE,
)
_CUSOLVER_LINALG_FUNCS = frozenset({"svd", "svdvals", "eigh", "eigvalsh"})
_LAUNCHER_FILENAME_RE = re.compile(r"(?:^colab_run\.py$|^run_.*\.py$|^launch.*\.py$|_launcher\.py$|_pod\.py$)", re.IGNORECASE)
_WORKER_TARGET_RE = re.compile(
    r"(?:stage_[ab]\b|_bench\.py\b|_eval\.py\b|_runner\b|stage_a_runner\b|\.stage_[ab]\b|probe_[a-z0-9_]+\.py\b|\bprobe_[a-z0-9_]+\b)",
    re.IGNORECASE,
)
_SHELL_DIRECT_WORKER_RE = re.compile(
    r"\bpython(?:3(?:\.\d+)?)?\b[^\n]*(?:-m\s+[A-Za-z0-9_.]*(?:stage_[ab]|eval|bench|runner|probe)\b|[A-Za-z0-9_/.-]*(?:_bench|_eval|stage_[ab]|_runner|probe_[a-z0-9_]+)\.py\b)",
    re.IGNORECASE,
)
_SCHED_MARKERS = ("velarun.scheduler", "vr-par", "Scheduler(", "run_batch(", "EvalBatchPlugin")
_SCHED_AST_SYMBOLS = frozenset({"Scheduler", "run_batch", "EvalBatchPlugin"})
_RESUME_AST_SYMBOLS = frozenset({
    "run_resumable_eval",
    "run_celeris_resumable_eval",
    "load_partial_records",
    "append_partial_records",
    "PartialAppendSession",
    "ResumableLog",
    "partial_path_for",
})
_INFER_AST_SYMBOLS = frozenset({
    "Celeris",
    "InferenceEngine",
    "ContinuousBatchDecoder",
    "AutoModelForCausalLM",
    "from_pretrained",
    "run_celeris_resumable_eval",
})
_SPOOF_ENV_KEYS = frozenset({
    "VR_EVAL_BS_CTRL",
    "VR_EVAL_BS_CTRL_FILE",
    "VR_EVAL_BS_ACK",
    "VR_EVAL_BS_ACK_FILE",
    "VR_SCHED_PID",
    "VR_SCHED_TOKEN",
    "VR_SCHED_HANDSHAKE",
})
_FORBIDDEN_GUARD_SYMBOLS = (
    "allow_reference_generate",
    "_is_active_cuda_process",
    "_celeris_strict_guarded",
    "_celeris_orig_generate",
    "install_strict_guards",
)
_BENIGN_TRY_OWNERS = frozenset({
    "os", "sys", "path", "pathlib", "shutil", "json", "time", "re", "math",
    "logging", "warnings", "gc", "importlib", "subprocess", "tempfile", "glob",
    "hashlib", "base64", "urllib", "requests", "socket", "threading", "atexit",
})
_BENIGN_TRY_CALLS = frozenset({
    "open", "print", "int", "float", "str", "bool", "len", "dict", "list", "set",
    "tuple", "getattr", "setattr", "delattr", "hasattr", "isinstance", "issubclass",
    "next", "iter", "min", "max", "sum", "sorted", "enumerate", "zip", "range",
    "Path", "remove", "unlink", "rmdir", "makedirs", "mkdir", "stat", "getsize",
    "exists", "isfile", "isdir", "loads", "load", "dumps", "dump", "close",
    "flush", "read_text", "write_text", "read_bytes", "write_bytes", "replace",
    "rmtree", "copy", "copy2", "copyfile", "collect", "sleep", "kill", "killpg",
    "find_spec", "import_module", "distribution",
})
_SKIP_DIRS = frozenset({
    ".git", ".venv", "venv", "__pycache__", "build", "dist", "node_modules", ".pytest_cache",
})

# A-Class Zero-Exception Invariants: NEVER honor `# celeris-allow:` / `# vr-lint-allow:` pragmas!
# Legitimate algorithm-level escape hatches belong in B-Class (`EngineOverride`, `AttentionIntervention`,
# `perf_mode`, `prefill_fn`, etc.), which are surfaced loudly on console via `scan_bypass_audit()`.
A_CLASS_ZERO_EXCEPTION_RULES = frozenset({
    "RAW_AUTOREGRESSIVE_LOOP",
    "BYPASSED_VELARUN_SCHEDULER",
    "LOCKED_EVAL_BS_ONE",
    "HARDCODED_BS_CAP",
    "HARDCODED_VRAM_TIER",
    "BYPASS_STRICT_GUARD",
})

_UNSET = object()


@dataclass(frozen=True)
class LintFinding:
    path: str
    lineno: int
    priority: str  # "P0" | "P1"
    code: str
    message: str


@dataclass(frozen=True)
class BypassAuditEntry:
    """One glass-box audited pragma or explicit `EngineOverride(...)` surfaced directly to console."""

    path: str
    lineno: int
    kind: str  # "pragma_inline" | "pragma_file" | "pragma_no_resume" | "engine_override"
    detail: str
    snippet: str = ""
    risk: str = "high"  # "high" (GPU/engine/inference override) | "low" (benign cpu/io/cache-hygiene pragma)


_HIGH_RISK_BYPASS_RE = re.compile(
    r"\b("
    r"generate|perf_mode|eager|piecewise|paged|use_paged_cache|batch_size|eval_bs|"
    r"chunk_size|vram|cuda|celeris|evalbatch|scheduler|override|prefill_fn|"
    r"prefill_batch_fn|step_hook|backend|hook|attention|attn|forbid_math_sdpa|"
    r"token_budget|radix|speculative|parity|forward_decode|logits_to_keep|"
    r"no_resume|skip_resume|model\s*\("
    r")\b",
    re.IGNORECASE,
)
_LOW_RISK_PRAGMA_RE = re.compile(
    r"\b("
    r"cpu[\s_-]*only|byte[\s_-]*capped|lru|restores?\s+pre[\s_-]*existing|"
    r"nltk|tokenizer|json|dataset|split\s+probe|sandboxed|checker|csv|yaml|"
    r"regex|cpu\s+fallback|autoprocessor|cache\s+read|non[\s_-]*fatal|cleanup"
    r")\b",
    re.IGNORECASE,
)
_LOW_RISK_STMT_RE = re.compile(r"^\s*(?:except\b|finally\s*:|setattr\s*\(|delattr\s*\()")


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


def _has_pragma(lines: list[str], lineno: int, pattern: re.Pattern[str], *, whole_file: bool = False) -> bool:
    if whole_file:
        return any(pattern.search(ln) for ln in lines)
    for idx in (lineno - 1, lineno - 2):
        if 0 <= idx < len(lines) and pattern.search(lines[idx]):
            return True
    return False


def _has_file_pragma(lines: list[str], rule_code: str) -> bool:
    """Require explicit file-scoped header pragma `# velarun-allow-file:` / `# celeris-allow-file:` (first 20 lines).

    Also supports a standalone top-of-file comment-only `# celeris-allow:` in the first 5 lines
    for backward compatibility, while preventing mid-file inline `# celeris-allow:` comments
    from silently suppressing unrelated file-level checks!
    """
    head = lines[:20]
    for idx, ln in enumerate(head):
        m = _ALLOW_FILE_RE.search(ln)
        if m:
            codes_raw = m.group(1)
            if not codes_raw:
                return True
            allowed = {c.strip() for c in codes_raw.split(",") if c.strip()}
            if rule_code in allowed or "ALL" in allowed:
                return True
        if idx < 5:
            stripped = ln.strip()
            if stripped.startswith("#") and _ALLOW_CELERIS_RE.match(stripped):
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


def _try_body_may_run_gpu(body: Sequence[ast.stmt]) -> bool:
    """Return True if a `try:` block executes calls beyond pure imports / stdlib file/json housekeeping."""
    has_non_import = False
    for stmt in body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        has_non_import = True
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
    yield node
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, ast.stmt):
            continue
        yield from _iter_scope_exprs(ch)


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
) -> set[str]:
    """Collect variables bound to Celeris/ContinuousBatchDecoder within the current function/module scope only."""
    out = set(parent_vars) if parent_vars else set()
    for p in shadowed_params:
        out.discard(p.lower())
    for stmt in _iter_scope_stmts(stmts):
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
) -> set[str]:
    """Track variables bound to `len(...)` within the current scope (catches `n = len(items); range(0, n, bs)`)."""
    out = set(parent_vars) if parent_vars else set()
    for p in shadowed_params:
        out.discard(p)
    for stmt in _iter_scope_stmts(stmts):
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


def _expr_is_cpu(node: ast.AST, cpu_vars: set[str]) -> bool:
    if _expr_has_cuda_transfer(node):
        return False
    if _expr_has_cpu_transfer(node):
        return True
    base = _base_var_name(node)
    if base and base in cpu_vars:
        return True
    if isinstance(node, ast.UnaryOp):
        return _expr_is_cpu(node.operand, cpu_vars)
    if isinstance(node, ast.BinOp):
        return _expr_is_cpu(node.left, cpu_vars) or _expr_is_cpu(node.right, cpu_vars)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in ("get", "values", "items", "float", "double", "half", "bfloat16", "detach", "clone", "contiguous", "transpose", "permute", "reshape", "view", "squeeze", "unsqueeze", "clamp", "clamp_min", "clamp_max", "flip"):
            return _expr_is_cpu(node.func.value, cpu_vars)
    return False


def _collect_scope_cpu_vars(
    stmts: Sequence[ast.stmt],
    parent_cpu_vars: set[str] | None = None,
    cpu_returning_fns: dict[str, set[int]] | None = None,
    shadowed_params: Sequence[str] = (),
) -> set[str]:
    """Track variables proven to hold CPU tensors/containers in the current scope."""
    cpu_vars = set(parent_cpu_vars) if parent_cpu_vars else set()
    for p in shadowed_params:
        cpu_vars.discard(p)
    fn_ret = cpu_returning_fns or {}
    sub_assign_cpu: dict[str, bool] = {}

    for stmt in _iter_scope_stmts(stmts):
        if isinstance(stmt, ast.Assign):
            val = stmt.value
            # Direct call to a known CPU-returning function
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

    # Pass 1: find functions whose return value(s) are proven CPU-derived
    cpu_returning_fns: dict[str, set[int]] = {}
    for fn_name, fn in fn_defs.items():
        c_vars = _collect_scope_cpu_vars(fn.body, set(), {})
        ret_sets: list[set[int]] = []
        for stmt in _iter_scope_stmts(fn.body):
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

    # Pass 2: check all call sites within the module to identify params always passed CPU arguments
    call_param_status: dict[str, dict[str, list[bool]]] = {}

    def _scan_calls(stmts: Sequence[ast.stmt], c_vars: set[str]) -> None:
        for stmt in _iter_scope_stmts(stmts):
            for sub in _iter_scope_exprs(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in fn_defs:
                    callee = fn_defs[sub.func.id]
                    pos_params = [a.arg for a in callee.args.posonlyargs] + [a.arg for a in callee.args.args]
                    rec = call_param_status.setdefault(sub.func.id, {})
                    for i, arg in enumerate(sub.args):
                        if i < len(pos_params):
                            rec.setdefault(pos_params[i], []).append(_expr_is_cpu(arg, c_vars))
                    for kw in sub.keywords:
                        if kw.arg is not None:
                            rec.setdefault(kw.arg, []).append(_expr_is_cpu(kw.value, c_vars))

    mod_cpu = _collect_scope_cpu_vars(tree.body, set(), cpu_returning_fns)
    _scan_calls(tree.body, mod_cpu)
    for fn in fn_defs.values():
        fn_cpu = _collect_scope_cpu_vars(fn.body, mod_cpu, cpu_returning_fns, _func_param_names(fn))
        _scan_calls(fn.body, fn_cpu)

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


def _check_unclosed_celeris_in_scope(
    stmts: Sequence[ast.stmt],
    *,
    lines: list[str],
    path: str,
    findings: list[LintFinding],
) -> None:
    """Flag `Celeris(...)` / `InferenceEngine(...)` instantiated outside `with` without `.close()` / ownership transfer."""
    scope_stmts = list(_iter_scope_stmts(stmts))
    safe_call_ids: set[int] = set()
    assigned_vars: list[tuple[str, int, int]] = []  # (var_name, lineno, call_id)
    all_celeris_calls: list[tuple[int, int, str]] = []  # (call_id, lineno, cname)

    for stmt in scope_stmts:
        if isinstance(stmt, ast.With):
            for item in stmt.items:
                if isinstance(item.context_expr, ast.Call) and _call_name(item.context_expr) in ("Celeris", "InferenceEngine"):
                    safe_call_ids.add(id(item.context_expr))
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            for sub in _iter_direct_returned_nodes(stmt.value):
                if isinstance(sub, ast.Call) and _call_name(sub) in ("Celeris", "InferenceEngine"):
                    safe_call_ids.add(id(sub))
        elif isinstance(stmt, ast.Assign):
            if isinstance(stmt.value, ast.Call) and _call_name(stmt.value) in ("Celeris", "InferenceEngine"):
                cid = id(stmt.value)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        assigned_vars.append((tgt.id, getattr(stmt.value, "lineno", 1), cid))
                        safe_call_ids.add(cid)
                    elif isinstance(tgt, (ast.Attribute, ast.Subscript)):
                        safe_call_ids.add(cid)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if isinstance(stmt.value, ast.Call) and _call_name(stmt.value) in ("Celeris", "InferenceEngine"):
                cid = id(stmt.value)
                if isinstance(stmt.target, ast.Name):
                    assigned_vars.append((stmt.target.id, getattr(stmt.value, "lineno", 1), cid))
                    safe_call_ids.add(cid)
                elif isinstance(stmt.target, (ast.Attribute, ast.Subscript)):
                    safe_call_ids.add(cid)

        for sub in _iter_scope_exprs(stmt):
            if isinstance(sub, ast.Call):
                cn = _call_name(sub)
                if cn in ("Celeris", "InferenceEngine"):
                    all_celeris_calls.append((id(sub), getattr(sub, "lineno", 1), cn))
                elif cn in ("enter_context", "set_engine", "get_or_create_engine"):
                    for arg in list(sub.args) + [kw.value for kw in sub.keywords]:
                        if isinstance(arg, ast.Call) and _call_name(arg) in ("Celeris", "InferenceEngine"):
                            safe_call_ids.add(id(arg))
                        elif isinstance(arg, ast.Lambda) and isinstance(arg.body, ast.Call) and _call_name(arg.body) in ("Celeris", "InferenceEngine"):
                            safe_call_ids.add(id(arg.body))
            elif isinstance(sub, ast.Yield) and sub.value is not None:
                for ysub in _iter_direct_returned_nodes(sub.value):
                    if isinstance(ysub, ast.Call) and _call_name(ysub) in ("Celeris", "InferenceEngine"):
                        safe_call_ids.add(id(ysub))

    # Flag bare / chained `Celeris(...).generate(...)` outside `with`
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

    if not assigned_vars:
        return

    closed_or_transferred: set[str] = set()
    for stmt in scope_stmts:
        if isinstance(stmt, ast.With):
            for item in stmt.items:
                if isinstance(item.context_expr, ast.Name):
                    closed_or_transferred.add(item.context_expr.id)
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            for sub in _iter_direct_returned_nodes(stmt.value):
                if isinstance(sub, ast.Name):
                    closed_or_transferred.add(sub.id)
        elif isinstance(stmt, ast.Assign):
            if any(isinstance(t, (ast.Subscript, ast.Attribute)) for t in stmt.targets):
                for sub in _iter_direct_returned_nodes(stmt.value):
                    if isinstance(sub, ast.Name):
                        closed_or_transferred.add(sub.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, (ast.Subscript, ast.Attribute)) and stmt.value is not None:
            for sub in _iter_direct_returned_nodes(stmt.value):
                if isinstance(sub, ast.Name):
                    closed_or_transferred.add(sub.id)

        for sub in _iter_scope_exprs(stmt):
            if isinstance(sub, ast.Call):
                cn = _call_name(sub)
                if cn in ("close", "__exit__") and isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                    closed_or_transferred.add(sub.func.value.id)
                elif cn in ("append", "extend", "setdefault", "update", "enter_context", "set_engine", "get_or_create_engine"):
                    for arg in sub.args:
                        if isinstance(arg, ast.Name):
                            closed_or_transferred.add(arg.id)
                    for kw in sub.keywords:
                        if isinstance(kw.value, ast.Name):
                            closed_or_transferred.add(kw.value.id)
            elif isinstance(sub, ast.Yield) and sub.value is not None:
                for ysub in _iter_direct_returned_nodes(sub.value):
                    if isinstance(ysub, ast.Name):
                        closed_or_transferred.add(ysub.id)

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


_METHOD_CYCLE_ATTR_PREFIXES = (
    "update_",
    "forward",
    "step",
    "decode",
    "prefill",
    "apply_",
    "crop",
    "reorder",
    "get_",
    "set_",
    "reset",
)
_METHOD_CYCLE_ATTR_SUFFIXES = (
    "_forward",
    "_state",
    "_step",
    "_fn",
    "_update",
)
_CPU_CACHE_BUDGET_TOKENS = frozenset({
    "max_cpu_mb",
    "max_bytes",
    "max_cache_bytes",
    "max_entries",
    "max_items",
    "max_gb",
    "max_mb",
    "nbytes",
    "element_size",
    "evict",
    "popitem",
    "OrderedDict",
    "lru_cache",
    "maxsize",
    "_evict",
    "ByteBudgetCache",
    "ManagedLRUCache",
    "create_cache",
    "ResourceScope",
    "resource_scope",
})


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


_DUPLICATED_MODEL_CFG_ATTRS = frozenset({
    "mamba_n_heads",
    "mamba_num_heads",
    "mamba_d_head",
    "mamba_head_dim",
    "mamba_d_state",
    "ssm_state_size",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
})


_CLEANUP_METHOD_NAMES = frozenset({
    "close", "unlink", "remove", "rmtree", "flush", "sync", "join", "cancel",
    "terminate", "kill", "killpg", "release", "clear", "pop", "discard", "empty_cache",
})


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


def _check_zero_trust_anti_bugs_in_scope(
    stmts: Sequence[ast.stmt],
    *,
    imported_names: set[str],
    lines: list[str],
    path: str,
    findings: list[LintFinding],
    enclosing_names: set[str] | None = None,
) -> None:
    """Zero-Trust P1 checks: BOUND_METHOD_CYCLE_RESTORE, UNBOUNDED_CPU_TENSOR_CACHE, UNMANAGED_RESIDENT_ENGINE."""
    scope_stmts = list(_iter_scope_stmts(stmts))

    # --- 1) BOUND_METHOD_CYCLE_RESTORE ---
    # Track `orig_var = getattr(obj, "method", ...)` or `orig_var = obj.method` on non-module objects.
    bound_captures: dict[str, tuple[str, str]] = {}  # orig_var -> (obj_name, attr_name)
    for stmt in scope_stmts:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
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

    if bound_captures:
        for stmt in scope_stmts:
            if not (isinstance(stmt, ast.Try) and stmt.finalbody):
                continue
            # Check if finally block already safely cleans up via delattr / __dict__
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

    # --- 2) UNMANAGED_RESIDENT_ENGINE ---
    has_celeris_ctor = False
    preloaded_engine_hits: list[int] = []
    for stmt in scope_stmts:
        for sub in _iter_scope_exprs(stmt):
            if isinstance(sub, ast.Call):
                cn = _call_name(sub)
                if cn in ("Celeris", "InferenceEngine"):
                    has_celeris_ctor = True
                elif (
                    cn == "get"
                    and isinstance(sub.func, ast.Attribute)
                    and len(sub.args) >= 1
                    and isinstance(sub.args[0], ast.Constant)
                    and sub.args[0].value == "engine"
                ):
                    recv = _root_attr_name(sub.func.value).lower()
                    if "preloaded" in recv or "resident" in recv:
                        preloaded_engine_hits.append(getattr(sub, "lineno", 1))
            elif (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.slice, ast.Constant)
                and sub.slice.value == "engine"
            ):
                recv = _root_attr_name(sub.value).lower()
                if "preloaded" in recv or "resident" in recv:
                    preloaded_engine_hits.append(getattr(sub, "lineno", 1))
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
                            'slot (`ctx.get_or_create_engine(...)` / `resident_extras["celeris_engine"]`), risking duplicate '
                            "fixed VRAM pool allocations! Use `ctx.get_or_create_engine(...)` or `# vr-lint-allow: <reason>`."
                        ),
                    )
                )

    # --- 2a) RAW_RESIDENT_EXTRAS_PLUMBING (raw dict `preloaded.get("resident_extras")`) ---
    if "celeris" in imported_names or "Celeris" in imported_names or "velarun" in imported_names or "EvalBatchClient" in imported_names:
        seen_re_lines: set[int] = set()
        for stmt in scope_stmts:
            for sub in _iter_scope_exprs(stmt):
                hit_ln: int | None = None
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and len(sub.args) >= 1
                    and isinstance(sub.args[0], ast.Constant)
                    and sub.args[0].value == "resident_extras"
                ):
                    hit_ln = getattr(sub, "lineno", 1)
                elif (
                    isinstance(sub, ast.Subscript)
                    and isinstance(sub.slice, ast.Constant)
                    and sub.slice.value == "resident_extras"
                ):
                    hit_ln = getattr(sub, "lineno", 1)
                if hit_ln is not None and hit_ln not in seen_re_lines and not _has_pragma(lines, hit_ln, _ALLOW_CELERIS_RE):
                    seen_re_lines.add(hit_ln)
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

    # --- 2b) DUPLICATED_MODEL_CONFIG_GUESS (hand-rolled HF Mamba/Linear config getattr drift) ---
    if "celeris" in imported_names or "Celeris" in imported_names or "InferenceEngine" in imported_names:
        seen_guess_lines: set[int] = set()
        for stmt in scope_stmts:
            for sub in _iter_scope_exprs(stmt):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "getattr"
                    and len(sub.args) >= 2
                    and isinstance(sub.args[1], ast.Constant)
                    and isinstance(sub.args[1].value, str)
                    and sub.args[1].value in _DUPLICATED_MODEL_CFG_ATTRS
                ):
                    ln = getattr(sub, "lineno", 1)
                    if ln not in seen_guess_lines and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                        seen_guess_lines.add(ln)
                        attr_s = sub.args[1].value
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

    # --- 3) UNBOUNDED_CPU_TENSOR_CACHE (dict storing CPU-cloned cache without byte budget) ---
    cpu_clone_calls: list[int] = []
    stores_into_cache_dict = False
    scope_tokens: set[str] = set(enclosing_names) if enclosing_names else set()
    for stmt in scope_stmts:
        for sub in _iter_scope_exprs(stmt):
            if isinstance(sub, ast.Name):
                scope_tokens.add(sub.id)
            elif isinstance(sub, ast.Attribute):
                scope_tokens.add(sub.attr)
            elif isinstance(sub, ast.Call):
                cn = _call_name(sub)
                scope_tokens.add(cn)
                if cn in ("_clone_hybrid_cache", "clone_hybrid_cache", "clone_cache"):
                    for kw in sub.keywords:
                        if (
                            kw.arg == "device"
                            and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                            and kw.value.value.lower() == "cpu"
                        ):
                            cpu_clone_calls.append(getattr(sub, "lineno", 1))
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Subscript):
                    base = _root_attr_name(tgt.value).lower()
                    if "cache" in base or "store" in base or "hist" in base or "prefix" in base:
                        stores_into_cache_dict = True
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

    # --- 3b) UNMANAGED_PREFILL_CLOSURE_CACHE (P1): plain dict caching prefill closures across arms without eviction ---
    pf_cache_writes: list[tuple[int, str]] = []
    cleared_bases: set[str] = set()
    for stmt in scope_stmts:
        for sub in _iter_scope_exprs(stmt):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ("clear", "pop"):
                cleared_bases.add(_root_attr_name(sub.func.value).lower())
        if isinstance(stmt, ast.For):
            for fsub in ast.walk(stmt):
                if isinstance(fsub, ast.Assign) and isinstance(fsub.value, ast.Call):
                    fcall_low = _call_name(fsub.value).lower()
                    if "prefill" in fcall_low and ("make_" in fcall_low or "build_" in fcall_low or "create_" in fcall_low):
                        for tgt in fsub.targets:
                            if isinstance(tgt, ast.Subscript):
                                bname = _root_attr_name(tgt.value).lower()
                                pf_cache_writes.append((getattr(fsub, "lineno", 1), bname))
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


def _inspect_ast_markers(tree: ast.Module) -> dict[str, Any]:
    """Pure-AST detection of inference, JSON writing, resume, scheduler, model vars, and EvalBatchClient usage."""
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

    parent_map: dict[ast.AST, ast.AST] = {}
    for par in ast.walk(tree):
        for ch in ast.iter_child_nodes(par):
            parent_map[ch] = par

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "velarun.scheduler" or alias.name.startswith("velarun.scheduler."):
                    has_sched_markers = True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "velarun.scheduler" or mod.startswith("velarun.scheduler."):
                has_sched_markers = True
            for alias in node.names:
                nm = alias.name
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
            elif cn in ("EvalBatchClient", "EvalBatchWorker"):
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
                _explicit_dis = False
                for kw in node.keywords:
                    if kw.arg == "batch_ctl" and isinstance(kw.value, ast.Constant) and kw.value.value in (None, False, "none"):
                        _explicit_dis = True
                        break
                if not _explicit_dis:
                    has_declarative_celeris = True
            if cn in ("EvalBatchClient", "EvalBatchWorker"):
                eval_ctl_call_count += 1
                par = parent_map.get(node)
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
        "uses_inference": uses_inference,
        "writes_json": writes_json,
        "has_resume": has_resume,
        "has_sched_markers": has_sched_markers,
        "has_subprocess_exec": has_subprocess_exec,
        "has_subprocess_worker_target": has_subprocess_worker_target,
        "model_var_names": model_var_names,
        "celeris_var_names": celeris_var_names,
        "has_declarative_celeris": has_declarative_celeris,
        "has_used_eval_batch_client": has_used_eval_batch_client,
        "has_dead_eval_batch_client": has_dead_eval_batch_client,
    }


def lint_source(source: str, *, path: str = "<string>") -> list[LintFinding]:
    """Run strict AST + pragma anti-bypass lint checks on Python source code."""
    findings: list[LintFinding] = []
    p_obj = Path(path)
    if p_obj.suffix.lower() == ".sh":
        return lint_shell_source(source, path=path)

    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        findings.append(
            LintFinding(path=path, lineno=exc.lineno or 1, priority="P0", code="SYNTAX_ERROR", message=str(exc))
        )
        return findings

    imports_velarun = _imports_pkg(tree, "velarun")
    imports_celeris = _imports_pkg(tree, "celeris")
    imports_ml_gpu = _imports_pkg(tree, "torch") or _imports_pkg(tree, "transformers")
    uses_ecosystem = imports_velarun or imports_celeris
    is_internal = _is_internal_lib_path(p_obj)
    is_test = _is_test_path(p_obj)

    markers = _inspect_ast_markers(tree)
    uses_inference: bool = bool(markers["uses_inference"])
    writes_json: bool = bool(markers["writes_json"])
    has_resume: bool = bool(markers["has_resume"])
    has_sched_markers: bool = bool(markers["has_sched_markers"])
    has_subprocess_exec: bool = bool(markers["has_subprocess_exec"])
    has_subprocess_worker_target: bool = bool(markers["has_subprocess_worker_target"])
    model_var_names: set[str] = markers["model_var_names"]
    has_declarative_celeris: bool = bool(markers.get("has_declarative_celeris", False))
    has_used_eval_batch_client: bool = bool(markers["has_used_eval_batch_client"])
    has_dead_eval_batch_client: bool = bool(markers["has_dead_eval_batch_client"])

    def _small_bs_cap_literal(vnode: ast.AST, cur_env: dict[str, object], *, upper: int = 64) -> int | None:
        """Detect hardcoded small BS cap literals (`2 <= c <= upper`) or `min(16, ...)` / `max(16, ...)` expressions."""
        ok_v, val_v = _const_val(vnode, cur_env)
        if ok_v and isinstance(val_v, int) and not isinstance(val_v, bool) and 2 <= val_v <= upper:
            return int(val_v)
        if isinstance(vnode, ast.Call) and _call_name(vnode) in ("min", "max"):
            for arg in vnode.args:
                hit = _small_bs_cap_literal(arg, cur_env, upper=upper)
                if hit is not None:
                    return hit
        return None

    fname = p_obj.name.lower()
    is_eval_script = any(tok in fname for tok in _EVAL_FILENAME_TOKENS)
    is_gpu_helper = is_eval_script or bool(_GPU_HELPER_FILENAME_RE.search(fname))
    cpu_returning_fns, fn_cpu_params = _analyze_module_cpu_provenance(tree)
    imported_names = _collect_imported_names(tree)

    uses_segmented_prefill = "SegmentedPrefillRunner" in source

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
        # 0) DISCARDED_POLL_BATCH_RESULT (P0): bare `ctl.poll_batch(...)` discarding returned batch size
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

        # 0b) FRAGILE_CACHE_ATTR_ACCESS (P1): direct `cache.layers[...].recurrent_states` / `conv_states`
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
        # A) Detect spoofing VR_EVAL_BS_* / VR_SCHED_* in os.environ[...] = ...
        if not is_internal and not is_test and isinstance(node, ast.Subscript):
            if (
                isinstance(node.ctx, (ast.Store, ast.Del))
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "environ"
            ):
                ok_k, kval = _const_val(node.slice, env)
                if ok_k and _is_spoof_env_key(str(kval)):
                    ln = getattr(node, "lineno", 1)
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P0",
                            code="BYPASS_STRICT_GUARD",
                            message=(
                                f"Direct mutation of `{kval}` is FORBIDDEN outside `velarun.Scheduler`; "
                                "do not spoof Scheduler IPC env vars."
                            ),
                        )
                    )

        # B) Detect direct references to internal strict-guard escape hatches in non-test code
        if not is_internal and not is_test:
            if isinstance(node, ast.Name) and node.id in _FORBIDDEN_GUARD_SYMBOLS:
                ln = getattr(node, "lineno", 1)
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P0",
                        code="BYPASS_STRICT_GUARD",
                        message=f"Referencing strict-guard symbol `{node.id}` is FORBIDDEN in non-test code.",
                    )
                )
            elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_GUARD_SYMBOLS:
                ln = getattr(node, "lineno", 1)
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=ln,
                        priority="P0",
                        code="BYPASS_STRICT_GUARD",
                        message=f"Accessing strict-guard attribute `{node.attr}` is FORBIDDEN in non-test code.",
                    )
                )

        if isinstance(node, ast.Call):
            ln = getattr(node, "lineno", 1)
            cname = _call_name(node)
            eff_kws = _iter_effective_keywords(node, env)

            # A1b) Forbid manual low-level C/CUDA malloc/free in user/probe scripts (use engine GC & ResourceScope!)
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

            # A2) Catch os.environ.update({...}), os.environ.setdefault(...), os.putenv(...) spoofing!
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

            if cname in ("EvalBatchClient", "EvalBatchWorker"):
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
                            small_cap = _small_bs_cap_literal(vnode, env, upper=64)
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
                if has_declarative_celeris and is_eval_script and not is_internal and not is_test:
                    if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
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

            if cname == "OomBackoffController":
                for kw_name, _vnode, ok_c, val, kln in eff_kws:
                    if kw_name == "max_batch_size" and ok_c and val == 1:
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=kln,
                                priority="P0",
                                code="LOCKED_EVAL_BS_ONE",
                                message="[A-CLASS ZERO-EXCEPTION] OomBackoffController(max_batch_size=1) locks batch size to 1 (pragmas ignored).",
                            )
                        )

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
                            small_cap = _small_bs_cap_literal(vnode, env, upper=64)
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

            # 1) Raw HF `model.generate(...)` or `getattr(model, "generate")(...)` bypassing Celeris
            if isinstance(node.func, ast.Attribute) and node.func.attr == "generate":
                owner = _root_attr_name(node.func.value).lower()
                if (
                    owner in model_var_names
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

            # 1a) SERIAL_SINGLE_ITEM_DECODE (P0): `for/while` calling `.generate([x])` or `.run([x])` with 1 item!
            if in_loop and not is_internal and not is_test and isinstance(node.func, ast.Attribute):
                owner = _root_attr_name(node.func.value).lower()
                if (
                    (cname == "generate")
                    or (cname == "run" and (uses_ecosystem or uses_inference) and owner not in _NON_DECODE_RUN_OWNERS)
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

            # 1b) Celeris / ContinuousBatchDecoder BS & pool anti-bypass + declarative guardrails:
            #   - `Celeris` / `InferenceEngine` auto-wires `batch_ctl="auto"` & `vram_utilization="auto"` by default!
            #     Only flag `MISSING_BATCH_CTL_WIRE` if caller EXPLICITLY disables `batch_ctl=None/False/"none"`.
            #   - Low-level `ContinuousBatchDecoder` still requires explicit `batch_ctl=`.
            #   - Flag hardcoded `num_blocks=<int>` or `vram_utilization=None` on `Celeris` (`HARDCODED_POOL_CAP`)
            #     unless routed through explicit `override=EngineOverride(...)` or `# celeris-allow: <reason>`.
            if (
                not is_internal
                and not is_test
                and cname in ("Celeris", "InferenceEngine", "ContinuousBatchDecoder")
            ):
                bctl_entries = [(ok_c, val, kln) for k, _vn, ok_c, val, kln in eff_kws if k == "batch_ctl"]
                explicitly_disabled_ctl = any(
                    ok_c and val in (None, False, "none") for ok_c, val, _kln in bctl_entries
                )
                if imports_velarun:
                    if cname == "ContinuousBatchDecoder":
                        missing_or_none = (not bctl_entries) or explicitly_disabled_ctl
                    else:
                        missing_or_none = explicitly_disabled_ctl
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
                if cname in ("Celeris", "InferenceEngine") and (uses_ecosystem or imports_celeris):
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
                and (uses_ecosystem or imports_celeris)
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

            # 1c) Static batch_size=1 / init_batch_size=1 on Celeris / ContinuousBatchDecoder (A-CLASS ZERO-EXCEPTION)
            if uses_ecosystem and not is_internal and not is_test and cname in ("generate", "run"):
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
                # 1c-2) FRAGMENTED_BENCH_LOOP (P1): calling `eng.generate(...)` inside nested `for arm: for bench:` loops!
                if cname == "generate" and isinstance(node.func, ast.Attribute):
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
                            and not uses_segmented_prefill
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

            # 1d) PREFILL_FULL_VOCAB_LOGITS (P1): `model(...)`, `self.model(...)`, `ctx.model(...)`, `eng.model(...)`, `model.forward(...)`
            if (
                (is_gpu_helper or uses_inference)
                and (uses_ecosystem or imports_ml_gpu)
                and not is_internal
                and not is_test
                and (len(node.args) > 0 or len(node.keywords) > 0)
            ):
                model_call_label: str | None = None
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id.lower() in model_var_names
                    and node.func.id.lower() not in scope_celeris_vars
                ):
                    model_call_label = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    attr_low = node.func.attr.lower()
                    if attr_low == "forward":
                        recv_name = _root_attr_name(node.func.value).lower()
                        if (
                            recv_name in model_var_names
                            and recv_name not in scope_celeris_vars
                            and (recv_name != "m" or isinstance(node.func.value, ast.Name))
                        ):
                            model_call_label = f"{recv_name}.forward"
                    elif (
                        attr_low in model_var_names
                        and attr_low != "m"
                        and attr_low not in scope_celeris_vars
                    ):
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

            # 1e) GPU_SMALL_BATCH_CUSOLVER (P1): `torch.linalg.{svd,svdvals,eigh,eigvalsh}` on non-.cpu() inside loop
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

            # 1f) FRAGILE_CACHE_ATTR_ACCESS (P1): `isinstance(..., DynamicCache)` in user scripts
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

            # 1g) UNBOUNDED_CPU_TENSOR_CACHE (P1): HybridPrefixCache(max_cpu_mb=0 or > 8192)
            if not is_internal and not is_test and cname == "HybridPrefixCache":
                for kw_name, _vnode, ok_c, val, kln in eff_kws:
                    if kw_name == "max_cpu_mb" and ok_c and isinstance(val, (int, float)):
                        if (val <= 0 or val > 8192) and not _has_pragma(lines, kln, _ALLOW_CELERIS_RE):
                            findings.append(
                                LintFinding(
                                    path=path,
                                    lineno=kln,
                                    priority="P1",
                                    code="UNBOUNDED_CPU_TENSOR_CACHE",
                                    message=(
                                        f"`HybridPrefixCache(max_cpu_mb={val})` disables or over-allocates the CPU prefix "
                                        "cache budget (>8192 MiB risks Host-RAM OOM-kill on Colab/L4); keep `max_cpu_mb` "
                                        "in `(0, 8192]` or annotate `# vr-lint-allow: <reason>`."
                                    ),
                                )
                            )

            # 2) Unjustified Celeris/VelaRun downgrades & unauthorized resume/heartbeat disabling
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

        # 2b) OOM_SWALLOWED_IN_EXCEPT (P0): `except Exception:` swallowing CUDA OOM inside GPU/celeris eval script!
        oom_try_flagged = False
        if (
            isinstance(node, ast.Try)
            and (uses_ecosystem or imports_ml_gpu)
            and (uses_inference or is_gpu_helper)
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

        # 2c) BROAD_EXCEPT_SWALLOWS_CODE_BUGS (P1): silent `except Exception: pass/return <default>` on non-cleanup blocks
        if (
            isinstance(node, ast.Try)
            and (uses_ecosystem or imports_ml_gpu)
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

        # 3) Hand-written fixed-step static batch loop `for i in range(0, len(...), bs):` or `n = len(...); range(0, n, bs)`
        if isinstance(node, ast.For) and uses_inference:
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

        # 3b) Hand-rolled token-by-token autoregressive loop calling forward_decode/model + argmax/multinomial
        if (uses_ecosystem or (imports_ml_gpu and uses_inference)) and not is_internal and not is_test and isinstance(node, (ast.While, ast.For)):
            ln = getattr(node, "lineno", 1)
            loop_calls: set[str] = set()
            has_model_call = False
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    cn = _call_name(sub)
                    loop_calls.add(cn)
                    if cn.lower() in model_var_names and cn.lower() not in scope_celeris_vars:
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

        # Recurse with per-function scoped constant propagation, Celeris vars, len vars, CPU provenance & loop tracking
        if isinstance(node, ast.ClassDef):
            cls_tokens: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    cls_tokens.add(sub.id)
                elif isinstance(sub, ast.Attribute):
                    cls_tokens.add(sub.attr)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and not is_internal and not is_test:
                    _check_zero_trust_anti_bugs_in_scope(
                        child.body,
                        imported_names=imported_names,
                        lines=lines,
                        path=path,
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
            child_env = _collect_scope_consts(node.body, env)
            child_celeris = _collect_scope_celeris_vars(node.body, scope_celeris_vars, pnames)
            child_len = _collect_scope_len_vars(node.body, scope_len_vars, pnames)
            seeded_cpu = (set(scope_cpu_vars) - set(pnames)) | fn_cpu_params.get(node.name, set())
            child_cpu = _collect_scope_cpu_vars(node.body, seeded_cpu, cpu_returning_fns, ())
            if not is_internal and not is_test:
                _check_unclosed_celeris_in_scope(node.body, lines=lines, path=path, findings=findings)
                if not _skip_zt_check:
                    _check_zero_trust_anti_bugs_in_scope(
                        node.body,
                        imported_names=imported_names,
                        lines=lines,
                        path=path,
                        findings=findings,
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

    mod_env = _collect_scope_consts(tree.body)
    mod_celeris = _collect_scope_celeris_vars(tree.body)
    mod_len = _collect_scope_len_vars(tree.body)
    mod_cpu = _collect_scope_cpu_vars(tree.body, set(), cpu_returning_fns)
    if not is_internal and not is_test:
        _check_unclosed_celeris_in_scope(tree.body, lines=lines, path=path, findings=findings)
        _check_zero_trust_anti_bugs_in_scope(
            tree.body,
            imported_names=imported_names,
            lines=lines,
            path=path,
            findings=findings,
        )
    for stmt in tree.body:
        _visit_node(stmt, mod_env, mod_celeris, mod_len, mod_cpu, in_loop=False, loop_ln=0)

    # 3b) HARDCODED_VRAM_TIER (P0): GPU-VRAM tier ladders (`if tot_vram_gib < 36.0:` / `total_memory < 24e9`)
    if not is_internal and not is_test and (uses_ecosystem or imports_ml_gpu):
        _VRAM_TIER_NAMES = {
            "tot_vram_gib",
            "tot_vram_gb",
            "total_vram_gib",
            "total_vram_gb",
            "gpu_vram_gb",
            "gpu_vram_gib",
            "gpu_mem_gb",
            "gpu_mem_gib",
            "vram_total_gb",
            "vram_total_gib",
            "total_memory",
        }

        def _has_vram_tier_ref(expr: ast.AST) -> str | None:
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Name) and sub.id.lower() in _VRAM_TIER_NAMES:
                    return sub.id
                if isinstance(sub, ast.Attribute) and sub.attr.lower() in _VRAM_TIER_NAMES:
                    return sub.attr
            return None

        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            if not any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops):
                continue
            sides = [node.left, *node.comparators]
            vram_sym: str | None = None
            tier_num: float | None = None
            for s in sides:
                if vram_sym is None:
                    vram_sym = _has_vram_tier_ref(s)
                if isinstance(s, ast.Constant) and isinstance(s.value, (int, float)) and not isinstance(s.value, bool):
                    fv = float(s.value)
                    if 8.0 <= fv <= 128.0:
                        tier_num = fv
            if vram_sym is not None and tier_num is not None:
                cln = getattr(node, "lineno", 1)
                findings.append(
                    LintFinding(
                        path=path,
                        lineno=cln,
                        priority="P0",
                        code="HARDCODED_VRAM_TIER",
                        message=(
                            f"[A-CLASS ZERO-EXCEPTION] Hardcoded GPU VRAM tier comparison (`{vram_sym}` vs `{tier_num:g}`) "
                            "embeds brittle card-specific branches (pragmas ignored)! Let `Celeris` continuous pool/chunk "
                            "sizing & OOM halving adapt automatically across 8G/24G/40G/80G/96G GPUs."
                        ),
                    )
                )

    # 4) Eval/bench/stage/runner script checks (pure AST markers + file-scoped pragmas!)
    if (
        is_eval_script
        and uses_inference
        and writes_json
        and not has_resume
        and not _has_pragma(lines, 1, _ALLOW_NO_RESUME_RE, whole_file=True)
        and not _has_file_pragma(lines, "MISSING_ITEM_RESUME")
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

    # 4b) Bare GPU/LLM eval or probe script completely omitting `velarun` integration (closes zero-import blind spot!)
    if (
        is_eval_script
        and imports_ml_gpu
        and (uses_inference or writes_json)
        and not imports_velarun
        and not is_internal
        and not is_test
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

    # 5) Eval/stage script using velarun/celeris inference MUST instantiate AND use EvalBatchClient
    if (
        is_eval_script
        and uses_ecosystem
        and uses_inference
        and not is_internal
        and not is_test
        and not has_used_eval_batch_client
        and not _has_file_pragma(lines, "MISSING_EVAL_BATCH_CLIENT")
    ):
        dead_hint = (
            " (found unused/dead `EvalBatchClient(...)` variable never passed to `batch_ctl=` or `.poll_batch()`!)"
            if has_dead_eval_batch_client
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

    # 6) Launcher script bypassing velarun.Scheduler / vr-par via direct subprocess (A-CLASS ZERO-EXCEPTION)
    if (
        _LAUNCHER_FILENAME_RE.search(fname)
        and has_subprocess_exec
        and has_subprocess_worker_target
        and not has_sched_markers
        and not is_internal
        and not is_test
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

    return findings


def scan_bypass_audit_source(source: str, *, path: str = "<string>") -> list[BypassAuditEntry]:
    """Scan a single `.py`/`.sh` file for ALL explicit bypass pragmas & `EngineOverride(...)` calls.

    Pure in-memory AST + regex audit (ZERO disk files written) so Colab startup & `vr-lint`
    surface every single escape hatch directly to console logs.
    """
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
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return entries

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        cname = _call_name(node)
        if cname != "EngineOverride":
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


# Backwards-compatible alias
iter_python_files = iter_lint_files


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


if __name__ == "__main__":
    raise SystemExit(main())
