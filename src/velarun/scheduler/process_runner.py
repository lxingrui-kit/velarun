"""Subprocess runner (`run_one`) and failure/OOM log pattern classifiers for `velarun.scheduler`."""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from typing import Any, Callable

from velarun.scheduler.batch_control import EvalBatchController
from velarun.scheduler.budget import (
    DEADLINE_EXIT_CODE,
    EtaOverrunGuard,
    effective_job_timeout_s,
    parse_step_hb,
    should_stop_for_deadline,
)
from velarun.sys.guards import RAM_PRESSURE_RECYCLE_EXIT_CODE, TAINTED_RECYCLE_EXIT_CODE
from velarun.sys.proc import kill_proc_tree
from velarun.worker.nogo import NOGO_EXIT_CODE

FLASH_EVICT_EXIT_CODE = 86

OOM_PAT = re.compile(
    r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|"
    r"CUDA error: out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|"
    r"Triton Error \[(?:CUDA|HIP)\]: out of memory",
    re.IGNORECASE,
)
_MODEL_LOAD_OOM_PAT = re.compile(
    r"caching_allocator_warmup|from_pretrained|_load_pretrained_model|load_frozen_base_model",
    re.IGNORECASE,
)
_RESIDENT_ISOLATED_FAIL_PAT = re.compile(
    r"ResidentWorker had isolated failure|\[ResidentChain\]\[ERROR\] Isolated failure",
    re.IGNORECASE,
)
_DETERMINISTIC_NONRETRYABLE_PAT = re.compile(
    r"(?m)^(?:[\w.]+?\.)?"
    r"(VelarunBypassError|CelerisBypassError|GPUExclusiveLockTimeoutError|ModuleNotFoundError|ImportError|"
    r"SyntaxError|IndentationError|NameError|TypeError|AttributeError|UnboundLocalError)\s*:"
)
# Subset of deterministic failures that are guaranteed code/import/contract bugs (NOT transient lock
# contention like GPUExclusiveLockTimeoutError), eligible to trip global `--fail-fast-deterministic`.
DETERMINISTIC_CODE_BUG_EXCS: frozenset[str] = frozenset({
    "VelarunBypassError",
    "CelerisBypassError",
    "ModuleNotFoundError",
    "ImportError",
    "SyntaxError",
    "IndentationError",
    "NameError",
    "TypeError",
    "AttributeError",
    "UnboundLocalError",
})


def normalize_fail_fast_mode(mode: str | None = None) -> str:
    """Resolve `fail_fast` policy (`'deterministic'` | `'all'` | `'off'`), honoring `VR_FAIL_FAST` env."""
    raw = str(mode if mode is not None else os.environ.get("VR_FAIL_FAST", "deterministic")).strip().lower()
    if raw in ("0", "false", "no", "off", "none", "keep_going", "keep-going"):
        return "off"
    if raw in ("1", "true", "yes", "all", "any", "strict"):
        return "all"
    if raw in ("deterministic", "det", "code", "code_bug", ""):
        return "deterministic"
    raise ValueError(f"Unsupported fail_fast mode={mode!r}; expected 'deterministic', 'all', or 'off'")
_OOM_INUSE_RE = re.compile(r"Process(?:\s+\d+)?\s+has\s+([0-9.]+)\s*(GiB|MiB)\s+memory in use", re.IGNORECASE)
_OOM_ALLOC_RE = re.compile(r"([0-9.]+)\s*(GiB|MiB)\s+already allocated", re.IGNORECASE)
_OOM_TRIED_RE = re.compile(r"Tried to allocate\s+([0-9.]+)\s*(GiB|MiB)", re.IGNORECASE)
_ANSI_ESC_RE = re.compile(r"\x1b\[[0-9;]*m")
_STARTUP_SEC_RE = re.compile(r"\b(?:boot|total|init)=([0-9.]+)s\b")
_CELERIS_PLAN_MODE_RE = re.compile(
    r"\[celeris\]\s+(?:plan\([^)]*\):\s+.*?\bgraph=|active_mode=)(full|piecewise|eager)\b",
    re.IGNORECASE,
)
_CELERIS_DOWNGRADE_MODE_RE = re.compile(
    r"\[celeris\]\s+auto-downgrade\s+\S+\s*->\s*(full|piecewise|eager)\b",
    re.IGNORECASE,
)
_CHAIN_TASK_RE = re.compile(
    r"\[(?:ResidentWorker|IsolatedRunner)\]\s+\((\d+)/(\d+)\)\s+Task=([A-Za-z0-9_.-]+)"
)
_CHAIN_FAIL_RE = re.compile(
    r"\[(?:ResidentWorker|IsolatedRunner)\]\[ERROR\]\s+Isolated failure in task=([A-Za-z0-9_.-]+)"
)


def _to_gb(val: str, unit: str) -> float:
    x = float(val)
    return x / 1024.0 if unit.lower() == "mib" else x


def parse_oom_gb(log_text: str) -> float | None:
    """Extract estimated VRAM need (GiB) from a PyTorch CUDA OOM traceback."""
    inuse = [_to_gb(m.group(1), m.group(2)) for m in _OOM_INUSE_RE.finditer(log_text)]
    if not inuse:
        inuse = [_to_gb(m.group(1), m.group(2)) for m in _OOM_ALLOC_RE.finditer(log_text)]
    tried = [_to_gb(m.group(1), m.group(2)) for m in _OOM_TRIED_RE.finditer(log_text)]
    if not inuse and not tried:
        return None
    return round((max(inuse) if inuse else 0.0) + (max(tried) if tried else 0.0), 2)


def is_oom_log(log_text: str) -> bool:
    return bool(OOM_PAT.search(log_text or ""))


def is_resident_isolated_failure_log(log_text: str) -> bool:
    """Return True if `log_text` reports an isolated failure inside a resident chain worker."""
    return bool(_RESIDENT_ISOLATED_FAIL_PAT.search(log_text or ""))


def is_deterministic_nonretryable_log(log_text: str) -> str | None:
    """Return deterministic exception class name when retrying a failed job cannot possibly succeed."""
    text = log_text or ""
    if not text or is_oom_log(text):
        return None
    tb_parts = re.split(r"(?=Traceback \(most recent call last\):)", text)
    target = tb_parts[-1] if tb_parts else text
    matches = list(_DETERMINISTIC_NONRETRYABLE_PAT.finditer(target))
    return matches[-1].group(1) if matches else None


def is_model_load_oom_log(log_text: str) -> bool:
    """Return True when every fatal CUDA OOM in `log_text` occurred during model load, not batch execution."""
    text = log_text or ""
    if not is_oom_log(text) or not _MODEL_LOAD_OOM_PAT.search(text):
        return False
    tb_parts = re.split(r"(?=Traceback \(most recent call last\):)", text)
    tb_blocks = [p for p in tb_parts if p.startswith("Traceback (most recent call last):")]
    if tb_blocks:
        oom_blocks = [b for b in tb_blocks if is_oom_log(b)]
        if not oom_blocks:
            return False
        return all(bool(_MODEL_LOAD_OOM_PAT.search(b)) for b in oom_blocks)
    return True


def _print_painted(text: str, color: str | None = None, *, graph_mode: str | None = None) -> None:
    try:
        from velarun.logging import runlog as _rl

        if graph_mode is not None:
            print(_rl.wrap_line(_rl.paint_graph_mode(graph_mode, text=text)), flush=True)
        elif color is not None:
            print(_rl.wrap_line(_rl.paint(text, color)), flush=True)
        else:
            print(text, flush=True)
    except Exception:
        print(text, flush=True)


def run_one(
    name: str,
    cmd: str,
    log_dir: str,
    timeout_s: float,
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    step_timeout_s: float = 0.0,
    eta_overrun_ratio: float = 0.0,
    eval_ctrl: EvalBatchController | None = None,
    on_heartbeat: Callable[[str, dict], None] | None = None,
    on_graph_mode: Callable[[str, str], None] | None = None,
    on_chain_task: Callable[[str, int, int, str, bool], None] | None = None,
    on_pid: Callable[[str, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    ram_recycle_event: threading.Event | None = None,
) -> tuple[str, bool, float, str, int, int]:
    """Execute one job subprocess, streaming logs, watching `[step-hb]`, timeouts, and deadlines.

    Returns `(name, ok, elapsed_s, log_path, pid, returncode)`.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}.log")
    t0 = time.monotonic()

    if should_stop_for_deadline():
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"[vr-par] skipped before launch: session deadline reached (rc={DEADLINE_EXIT_CODE})\n")
        return name, False, 0.0, log_path, 0, DEADLINE_EXIT_CODE

    eff_timeout = effective_job_timeout_s(timeout_s) or float(timeout_s or 0.0)
    eta_guard = (
        EtaOverrunGuard(timeout_s=eff_timeout, ratio=eta_overrun_ratio)
        if (eta_overrun_ratio > 0 and eff_timeout > 0)
        else None
    )

    popen_kw: dict[str, Any] = {
        "shell": True,
        "cwd": cwd,
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if os.name == "posix":
        popen_kw["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kw)
    pid = int(proc.pid or 0)
    if on_pid is not None and pid > 0:
        try:
            on_pid(name, pid)
        except Exception:
            pass
    last_hb_ts = time.monotonic()
    last_output_ts = last_hb_ts
    abort_note: list[str] = []
    abort_rc: list[int] = []

    def _reader() -> None:
        nonlocal last_hb_ts, last_output_ts
        seen_alerts: set[str] = set()
        try:
            is_retry_log = os.path.isfile(log_path) and os.path.getsize(log_path) > 0
            with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
                if is_retry_log:
                    lf.write(f"\n===== [vr-par] RETRY ATTEMPT {name} =====\n")
                    lf.flush()
                assert proc.stdout is not None
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    now_m = time.monotonic()
                    last_output_ts = now_m
                    plain = _ANSI_ESC_RE.sub("", line).strip()
                    if "[ALERT]" in plain and plain not in seen_alerts:
                        seen_alerts.add(plain)
                        _print_painted(f"[vr-par] {name}: {plain}", "orange_red")
                    elif "[NO-GO]" in plain and plain not in seen_alerts:
                        seen_alerts.add(plain)
                        _print_painted(f"[vr-par] {name}: {plain}", "yellow")
                    elif "[StartupProfile]" in plain or "[celeris] init=" in plain:
                        verbose_st = os.environ.get("VR_VERBOSE_STARTUP", "").strip().lower() in ("1", "true", "yes")
                        if verbose_st:
                            if plain not in seen_alerts:
                                seen_alerts.add(plain)
                                _print_painted(f"[vr-par] {name}: {plain}", "dim")
                        else:
                            m_sec = _STARTUP_SEC_RE.search(plain)
                            if m_sec:
                                try:
                                    dt_val = float(m_sec.group(1))
                                except ValueError:
                                    dt_val = 0.0
                                is_init = "[celeris] init=" in plain
                                env_key = "VR_SLOW_INIT_SEC" if is_init else "VR_SLOW_STARTUP_SEC"
                                def_thr = 45.0 if is_init else 180.0
                                try:
                                    thr_s = float(os.environ.get(env_key, "") or def_thr)
                                except ValueError:
                                    thr_s = def_thr
                                if thr_s > 0.0 and dt_val >= thr_s:
                                    kind = "celeris init" if is_init else "startup"
                                    dedup_k = f"slow:{kind}:{int(dt_val)}"
                                    if dedup_k not in seen_alerts:
                                        seen_alerts.add(dedup_k)
                                        _print_painted(
                                            f"[vr-par] {name}: [WARN] slow {kind} ({dt_val:.1f}s >= {thr_s:.0f}s) — details in {os.path.basename(log_path)}",
                                            "yellow",
                                        )
                    elif "[celeris]" in plain:
                        m_dg = _CELERIS_DOWNGRADE_MODE_RE.search(plain)
                        if m_dg:
                            new_gm = m_dg.group(1).lower()
                            if on_graph_mode is not None:
                                try:
                                    on_graph_mode(name, new_gm)
                                except Exception:
                                    pass
                            if plain not in seen_alerts:
                                seen_alerts.add(plain)
                                _print_painted(f"[vr-par] {name}: {plain}", graph_mode=new_gm)
                        else:
                            m_pm = _CELERIS_PLAN_MODE_RE.search(plain)
                            if m_pm:
                                gm = m_pm.group(1).lower()
                                if on_graph_mode is not None:
                                    try:
                                        on_graph_mode(name, gm)
                                    except Exception:
                                        pass
                                dedup_k = f"gm:{gm}:{plain[:80]}"
                                # Strict Dark Cockpit: healthy `graph=full` is already reflected in `[vr-par] ... [FULL]`;
                                # only surface degraded plans (`piecewise`/`eager`) or when VR_VERBOSE_STARTUP=1.
                                show_plan = (
                                    gm != "full"
                                    or os.environ.get("VR_VERBOSE_STARTUP", "").strip().lower() in ("1", "true", "yes")
                                )
                                if show_plan and dedup_k not in seen_alerts:
                                    seen_alerts.add(dedup_k)
                                    _print_painted(f"[vr-par] {name}: {plain}", graph_mode=gm)
                            elif any(tag in plain for tag in ("[BYPASS]", "[INTERVENTION]", "[AUDIT]")):
                                if plain not in seen_alerts:
                                    seen_alerts.add(plain)
                                    c_tag = "yellow" if ("[BYPASS]" in plain or "custom_prefill_only=True" in plain) else "cyan"
                                    _print_painted(f"[vr-par] {name}: {plain}", c_tag)
                    elif any(tag in plain for tag in ("[FidelityAudit]", "[BypassAudit]", "[BYPASS]", "[INTERVENTION]", "[AUDIT]")):
                        if plain not in seen_alerts:
                            seen_alerts.add(plain)
                            c_tag = "yellow" if ("[BYPASS]" in plain or "[BypassAudit]" in plain or "custom_prefill_only=True" in plain) else "cyan"
                            _print_painted(f"[vr-par] {name}: {plain}", c_tag)
                    elif "[prefetch] downloading " in plain or "[prefetch] model " in plain:
                        suppress_pf = False
                        if "[prefetch] downloading " not in plain and "ready (" in plain:
                            m_pf = re.search(r"ready\s*\(([0-9]+(?:\.[0-9]+)?)s\)", plain)
                            if m_pf and float(m_pf.group(1)) < 1.0:
                                suppress_pf = os.environ.get("VR_VERBOSE_STARTUP", "").strip().lower() not in ("1", "true", "yes")
                        if not suppress_pf and plain not in seen_alerts:
                            seen_alerts.add(plain)
                            _print_painted(f"[vr-par] {name}: {plain}", "green" if "ready (" in plain else "cyan")

                    if on_chain_task is not None and ("ResidentWorker]" in plain or "IsolatedRunner]" in plain):
                        m_ct = _CHAIN_TASK_RE.search(plain)
                        if m_ct:
                            try:
                                on_chain_task(name, int(m_ct.group(1)), int(m_ct.group(2)), str(m_ct.group(3)), False)
                            except Exception:
                                pass
                        else:
                            m_cf = _CHAIN_FAIL_RE.search(plain)
                            if m_cf:
                                try:
                                    on_chain_task(name, 0, 0, str(m_cf.group(1)), True)
                                except Exception:
                                    pass

                    hb = parse_step_hb(line)
                    if hb is not None:
                        last_hb_ts = now_m
                        if eval_ctrl is not None:
                            eval_ctrl.observe_heartbeat(hb)
                        if on_heartbeat is not None:
                            try:
                                on_heartbeat(name, hb)
                            except Exception:
                                pass
                        if eta_guard is not None:
                            reason = eta_guard.observe(hb, elapsed_s=now_m - t0)
                            if reason and not abort_note:
                                abort_note.append(f"[vr-par] aborting {name}: {reason}")
                                abort_rc.append(124)
                                kill_proc_tree(proc)
                                break
        except Exception:
            pass

    rt = threading.Thread(target=_reader, daemon=True)
    rt.start()

    while proc.poll() is None:
        now_m = time.monotonic()
        elapsed = now_m - t0
        if cancel_event is not None and cancel_event.is_set():
            abort_note.append(f"[vr-par] cancelled {name}")
            abort_rc.append(130)
            kill_proc_tree(proc)
            break
        if ram_recycle_event is not None and ram_recycle_event.is_set():
            abort_note.append(
                f"[vr-par] Host-RAM watchdog recycling {name} cleanly before OOM-kill (rc={RAM_PRESSURE_RECYCLE_EXIT_CODE})"
            )
            abort_rc.append(RAM_PRESSURE_RECYCLE_EXIT_CODE)
            kill_proc_tree(proc)
            break
        if should_stop_for_deadline():
            abort_note.append(f"[vr-par] stopping {name}: session deadline reached (rc={DEADLINE_EXIT_CODE})")
            abort_rc.append(DEADLINE_EXIT_CODE)
            kill_proc_tree(proc)
            break
        if eff_timeout > 0 and elapsed > eff_timeout:
            abort_note.append(f"[vr-par] timeout {name}: exceeded {eff_timeout:.0f}s")
            abort_rc.append(124)
            kill_proc_tree(proc)
            break
        if step_timeout_s > 0:
            idle_s = now_m - max(last_hb_ts, last_output_ts)
            if idle_s > float(step_timeout_s):
                abort_note.append(f"[vr-par] step timeout {name}: silent for {idle_s:.0f}s > {step_timeout_s:.0f}s")
                abort_rc.append(124)
                kill_proc_tree(proc)
                break
        wait_s = 1.0
        if eff_timeout > 0:
            wait_s = min(wait_s, max(0.05, eff_timeout - elapsed))
        if step_timeout_s > 0:
            wait_s = min(wait_s, max(0.05, float(step_timeout_s) - (now_m - max(last_hb_ts, last_output_ts))))
        try:
            proc.wait(timeout=wait_s)
            break
        except subprocess.TimeoutExpired:
            pass

    rt.join(timeout=5.0)
    rc = abort_rc[0] if abort_rc else int(proc.returncode if proc.returncode is not None else 1)
    if abort_note:
        try:
            with open(log_path, "a", encoding="utf-8") as lf:
                for note in abort_note:
                    lf.write(note + "\n")
        except OSError:
            pass
    return name, (rc == 0), round(time.monotonic() - t0, 3), log_path, pid, rc


__all__ = [
    "DEADLINE_EXIT_CODE",
    "FLASH_EVICT_EXIT_CODE",
    "NOGO_EXIT_CODE",
    "OOM_PAT",
    "RAM_PRESSURE_RECYCLE_EXIT_CODE",
    "TAINTED_RECYCLE_EXIT_CODE",
    "is_deterministic_nonretryable_log",
    "is_model_load_oom_log",
    "is_oom_log",
    "is_resident_isolated_failure_log",
    "parse_oom_gb",
    "run_one",
]
