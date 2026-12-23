#!/usr/bin/env python3
"""Strict static anti-bypass linter (`vr-lint`) enforcing Celeris + VelaRun zero-bypass rules.

Once a codebase imports `velarun` or `celeris`, `vr-lint` enforces 100% genuine usage and flags
every shortcut as P0 (hard failure):
  - `BYPASS_CELERIS_GENERATE` (P0): raw `model.generate(...)` or `getattr(model, "generate")(...)`
  - `UNJUSTIFIED_DOWNGRADE` (P0): `perf_mode="eager"`, `forbid_math_sdpa=False`, `auto_token_budget=False`,
    `use_paged_cache=False`, `enable_hot_eval_bs=False`, `hot_upshift=False`
  - `LOCKED_EVAL_BS_ONE` (P0): `EvalBatchClient(..., max_batch_size=1)`, `poll_batch(..., cap=1)`,
    `OomBackoffController(..., max_batch_size=1)`, `generate(..., batch_size=1)`, `run(..., init_batch_size=1)`
  - `RAW_AUTOREGRESSIVE_LOOP` (P0): hand-rolled token-by-token `while`/`for` decode loop calling
    `forward_decode` + `argmax`/`multinomial` inside a `celeris`/`velarun` codebase
  - `STATIC_BATCH_LOOP` (P0): fixed-step `for i in range(0, len(...), bs):` in inference files
  - `MISSING_BATCH_CTL_WIRE` (P0): calling `Celeris(...)` / `ContinuousBatchDecoder(...)` in a
    `velarun`-importing file without passing `batch_ctl=`
  - `MISSING_EVAL_BATCH_CLIENT` (P0): eval/stage/runner inference script importing `velarun`/`celeris`
    without instantiating `EvalBatchClient`
  - `BYPASSED_VELARUN_SCHEDULER` (P0): Python launcher or `.sh` script directly invoking an eval/stage
    worker via `subprocess` / shell instead of `velarun.Scheduler` / `vr-par`
  - `BYPASS_STRICT_GUARD` (P0): non-test code invoking `allow_reference_generate`, spoofing
    `VR_EVAL_BS_CTRL` / `VR_SCHED_PID` / `VR_SCHED_TOKEN`, or patching strict guards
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
from typing import Iterable, Sequence

from velarun.logging import term

_ALLOW_CELERIS_RE = re.compile(r"#\s*(?:celeris|velarun)-allow\s*:\s*(\S.+)")
_ALLOW_NO_RESUME_RE = re.compile(r"#\s*user-approved-no-resume\s*:\s*(\S.+)")

_MODEL_OBJ_NAMES = frozenset({
    "model", "llm", "vlm", "base_model", "hf_model", "causal_lm", "net", "m",
})
_EVAL_FILENAME_TOKENS = ("eval", "bench", "probe", "infer", "run_", "stage_a", "stage_b", "runner", "arena")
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
    "AutoModelForCausalLM",
    "from_pretrained",
    "logits_to_keep",
)
_JSON_WRITE_MARKERS = (
    "atomic_write_json",
    "json.dump(",
    "json.dumps(",
)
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


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _is_len_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len"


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
    if any(tok in source for tok in _SCHED_MARKERS):
        return findings
    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _SHELL_DIRECT_WORKER_RE.search(stripped):
            if any(fl in stripped for fl in ("--dry-run", "--self-check", "--cpu-preflight", "--help")):
                continue
            if _has_pragma(lines, idx, _ALLOW_CELERIS_RE):
                continue
            findings.append(
                LintFinding(
                    path=path,
                    lineno=idx,
                    priority="P0",
                    code="BYPASSED_VELARUN_SCHEDULER",
                    message=(
                        "Shell script invokes an evaluation/benchmark worker directly, bypassing `velarun.Scheduler` / `vr-par` "
                        "(which disables live hot eval batch upshift & AutoProf). Route through `vr-par` / `velarun.Scheduler`."
                    ),
                )
            )
    return findings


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
    uses_inference = any(tok in source for tok in _INFER_MARKERS)

    has_eval_batch_client_call = False
    has_subprocess_exec = False

    for node in ast.walk(tree):
        # A) Detect spoofing VR_EVAL_BS_CTRL / VR_SCHED_PID / VR_SCHED_TOKEN in os.environ[...] = ...
        if not is_internal and not is_test and isinstance(node, ast.Subscript):
            if (
                isinstance(node.ctx, (ast.Store, ast.Del))
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "environ"
            ):
                ok_k, kval = _const_val(node.slice)
                if ok_k and str(kval) in _SPOOF_ENV_KEYS:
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

            if cname in ("EvalBatchClient", "EvalBatchWorker"):
                has_eval_batch_client_call = True
                # Check positional 3rd arg (max_batch_size) or keyword max_batch_size == 1
                if len(node.args) >= 3:
                    ok_p, pval = _const_val(node.args[2])
                    if ok_p and pval == 1 and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                        findings.append(
                            LintFinding(
                                path=path,
                                lineno=ln,
                                priority="P0",
                                code="LOCKED_EVAL_BS_ONE",
                                message="EvalBatchClient(..., 1) locks max_batch_size=1 and defeats hot upshifting.",
                            )
                        )
                for kw in node.keywords:
                    if kw.arg == "max_batch_size":
                        ok_c, val = _const_val(kw.value)
                        if ok_c and val == 1 and not _has_pragma(lines, getattr(kw, "lineno", ln), _ALLOW_CELERIS_RE):
                            findings.append(
                                LintFinding(
                                    path=path,
                                    lineno=getattr(kw, "lineno", ln),
                                    priority="P0",
                                    code="LOCKED_EVAL_BS_ONE",
                                    message="EvalBatchClient(max_batch_size=1) is a hollow bypass locking batch size to 1.",
                                )
                            )

            if cname == "OomBackoffController":
                for kw in node.keywords:
                    if kw.arg == "max_batch_size":
                        ok_c, val = _const_val(kw.value)
                        if ok_c and val == 1 and not _has_pragma(lines, getattr(kw, "lineno", ln), _ALLOW_CELERIS_RE):
                            findings.append(
                                LintFinding(
                                    path=path,
                                    lineno=getattr(kw, "lineno", ln),
                                    priority="P0",
                                    code="LOCKED_EVAL_BS_ONE",
                                    message="OomBackoffController(max_batch_size=1) locks batch size to 1.",
                                )
                            )

            if cname == "poll_batch":
                for kw in node.keywords:
                    if kw.arg == "cap":
                        ok_c, val = _const_val(kw.value)
                        if ok_c and val == 1 and not _has_pragma(lines, getattr(kw, "lineno", ln), _ALLOW_CELERIS_RE):
                            findings.append(
                                LintFinding(
                                    path=path,
                                    lineno=getattr(kw, "lineno", ln),
                                    priority="P0",
                                    code="LOCKED_EVAL_BS_ONE",
                                    message="`poll_batch(..., cap=1)` artificially clamps dynamic upshift to B=1.",
                                )
                            )

            if cname in ("Popen", "run", "call", "check_call", "check_output", "system"):
                owner = _root_attr_name(node.func.value).lower() if isinstance(node.func, ast.Attribute) else ""
                if owner in ("subprocess", "os"):
                    has_subprocess_exec = True

            # 1) Raw HF `model.generate(...)` or `getattr(model, "generate")(...)` bypassing Celeris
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
            elif (
                isinstance(node.func, ast.Call)
                and isinstance(node.func.func, ast.Name)
                and node.func.func.id == "getattr"
                and len(node.func.args) >= 2
            ):
                ok_g, gval = _const_val(node.func.args[1])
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

            # 1b) Celeris / ContinuousBatchDecoder invoked in a velarun-importing file WITHOUT batch_ctl=
            if (
                imports_velarun
                and not is_internal
                and not is_test
                and cname in ("Celeris", "InferenceEngine", "ContinuousBatchDecoder")
            ):
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                if "batch_ctl" not in kw_names and not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P0",
                            code="MISSING_BATCH_CTL_WIRE",
                            message=(
                                f"`{cname}(...)` called in a `velarun`-importing file without `batch_ctl=EvalBatchClient(...)`; "
                                "wire `batch_ctl=` so Scheduler live hot-upshift controls decode concurrency."
                            ),
                        )
                    )

            # 1c) Static batch_size=1 / init_batch_size=1 on Celeris / ContinuousBatchDecoder
            if uses_ecosystem and not is_internal and not is_test and cname in ("generate", "run"):
                for kw in node.keywords:
                    if kw.arg in ("batch_size", "init_batch_size"):
                        ok_c, val = _const_val(kw.value)
                        if ok_c and val == 1 and not _has_pragma(lines, getattr(kw, "lineno", ln), _ALLOW_CELERIS_RE):
                            findings.append(
                                LintFinding(
                                    path=path,
                                    lineno=getattr(kw, "lineno", ln),
                                    priority="P0",
                                    code="LOCKED_EVAL_BS_ONE",
                                    message=(
                                        f"Hardcoded `{kw.arg}=1` in `{cname}(...)` defeats continuous batching; "
                                        "drive batch size via `EvalBatchClient` or pass > 1."
                                    ),
                                )
                            )

            # 2) Unjustified Celeris/VelaRun downgrades & unauthorized resume/heartbeat disabling
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                ok_c, val = _const_val(kw.value)
                if not ok_c:
                    continue
                kln = getattr(kw, "lineno", ln)

                if (
                    (kw.arg == "perf_mode" and val == "eager")
                    or (
                        kw.arg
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

        # 3) Hand-written fixed-step static batch loop `for i in range(0, len(xs), bs):` in inference files (P0!)
        if isinstance(node, ast.For) and uses_inference:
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
                    if cn in _MODEL_OBJ_NAMES:
                        has_model_call = True
            if (("forward_decode" in loop_calls) or has_model_call) and ({"argmax", "multinomial"} & loop_calls):
                if not _has_pragma(lines, ln, _ALLOW_CELERIS_RE):
                    findings.append(
                        LintFinding(
                            path=path,
                            lineno=ln,
                            priority="P0",
                            code="RAW_AUTOREGRESSIVE_LOOP",
                            message=(
                                "Hand-rolled token-by-token decode loop (`forward_decode`/`model(...)` + `argmax`/`multinomial`) "
                                "bypasses `celeris.Celeris` / `ContinuousBatchDecoder`! Route through Celeris or "
                                "justify with `# celeris-allow: <reason>`."
                            ),
                        )
                    )

    # 4) Eval/bench/stage/runner script checks
    fname = p_obj.name.lower()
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

    # 4b) Bare GPU/LLM eval or probe script completely omitting `velarun` integration (closes zero-import blind spot!)
    if (
        is_eval_script
        and imports_ml_gpu
        and (uses_inference or writes_json)
        and not imports_velarun
        and not is_internal
        and not is_test
        and not _has_pragma(lines, 1, _ALLOW_CELERIS_RE, whole_file=True)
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

    # 5) Eval/stage script using velarun/celeris inference MUST instantiate EvalBatchClient
    if (
        is_eval_script
        and uses_ecosystem
        and uses_inference
        and not is_internal
        and not is_test
        and not has_eval_batch_client_call
        and not _has_pragma(lines, 1, _ALLOW_CELERIS_RE, whole_file=True)
    ):
        findings.append(
            LintFinding(
                path=path,
                lineno=1,
                priority="P0",
                code="MISSING_EVAL_BATCH_CLIENT",
                message=(
                    "Eval/stage inference script imports `velarun`/`celeris` without instantiating `EvalBatchClient`; "
                    "wire `EvalBatchClient` + `velarun.Scheduler(EvalBatchPlugin)` for live hot-upshift."
                ),
            )
        )

    # 6) Launcher script bypassing velarun.Scheduler / vr-par via direct subprocess
    if (
        _LAUNCHER_FILENAME_RE.search(fname)
        and has_subprocess_exec
        and _WORKER_TARGET_RE.search(source)
        and not any(tok in source for tok in _SCHED_MARKERS)
        and not is_internal
        and not is_test
        and not _has_pragma(lines, 1, _ALLOW_CELERIS_RE, whole_file=True)
    ):
        findings.append(
            LintFinding(
                path=path,
                lineno=1,
                priority="P0",
                code="BYPASSED_VELARUN_SCHEDULER",
                message=(
                    "Launcher script invokes an eval/stage worker directly via subprocess without `velarun.Scheduler` / `vr-par`! "
                    "Launch workers through `velarun.Scheduler(plugin=EvalBatchPlugin(hot_upshift=True))`."
                ),
            )
        )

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
