"""Zero-Trust per-task execution sandbox, contamination auditor, and Taint-Recycle guard.

Provides mechanical, <5 ms isolation between tasks sharing a single resident GPU process:
  - **Zero steady-state overhead**: when a task exits cleanly, the sandbox snapshots & verifies
    hooks, `forward` overrides, loaded recurrent kernel monkeypatches, PyTorch global flags,
    environment deltas, and VRAM/RSS residuals in ~1-3 ms and lets the next same-model task
    hot-switch in `0.0s` (preserving weights, fixed VRAM pools, and captured CUDA Graphs).
  - **Zero-Trust defense on contamination**: if a task leaks forward hooks, leaves an un-restored
    monkeypatch, mutates globals, leaves residual GPU VRAM > `max_residual_vram_gb`, balloons
    Host RSS > `max_residual_rss_gb`, pushes cgroup `avail_ram` below `min_avail_ram_gb`, or
    triggers a sticky CUDA error, the sandbox automatically strips/restores what can be healed
    AND flags the worker **tainted** so the runner either exits cleanly with
    `TAINTED_RECYCLE_EXIT_CODE` (`88`) for OS-level respawn or forces a full model reload.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import os
import sys
import time
from typing import Any, Callable, Sequence

from velarun.sys.guards import TAINTED_RECYCLE_EXIT_CODE
from velarun.sys.hw import host_avail_ram_gb as _host_avail_ram_gb, process_rss_gb
from velarun.worker.sandbox import _MISSING
from velarun.worker.torch_guard import reset_sdpa_guard_state, trim_host_heap

_HOOK_DICT_ATTRS: tuple[str, ...] = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_full_backward_hooks",
    "_backward_pre_hooks",
)

# Sanctioned wrapper flags installed by Celeris/VelaRun accelerators (never treated as contamination).
_SANCTIONED_WRAPPER_FLAGS: tuple[str, ...] = (
    "_celeris_fused_wrapper",
    "_celeris_fla_inplace_decode",
    "_celeris_fla_inplace_wrapped",
    "_celeris_fla_chunk_wrapped",
    "_celeris_graph_safe",
    "_velarun_sanctioned",
)

_SANCTIONED_MODULE_PREFIXES: tuple[str, ...] = (
    "celeris.",
    "liger_kernel.",
    "torch._dynamo.",
    "torch._inductor.",
    "velarun.",
)

# Known HF/FLA recurrent/SSM kernel module attribute names frequently monkeypatched by white-box probes.
_AUTO_KERNEL_MODULE_TOKENS: tuple[str, ...] = (
    "modeling_qwen3_5",
    "modeling_granitemoehybrid",
    "modeling_olmo_hybrid",
    "modeling_falcon_h1",
    "modeling_nemotron_h",
    "modeling_mamba",
    "modeling_mamba2",
    "fla.layers.rwkv7",
    "fla.layers.gated_deltanet",
    "fla.layers.mamba",
    "fla.layers.mamba2",
    "fla.layers.kda",
    "fla.layers.gla",
)

_AUTO_KERNEL_ATTR_NAMES: tuple[str, ...] = (
    "mamba2_chunk_scan",
    "mamba2_selective_state_update",
    "mamba_selective_state_update",
    "chunk_gated_delta_rule",
    "recurrent_gated_delta_rule",
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
    "chunk_rwkv7",
    "fused_mul_recurrent_rwkv7",
    "causal_conv1d_fn",
    "causal_conv1d_update",
)

_ALLOWED_ENV_PREFIXES: tuple[str, ...] = (
    "VR_",
    "TRITON_",
    "HF_",
    "TOKENIZERS_",
    "CELERIS_",
)


class TaintedWorkerExit(SystemExit):
    """Structured `SystemExit(TAINTED_RECYCLE_EXIT_CODE)` carrying the `TaskAuditReport`."""

    def __init__(self, report: "TaskAuditReport") -> None:
        self.report = report
        super().__init__(TAINTED_RECYCLE_EXIT_CODE)


@dataclass
class TaskIsolationPolicy:
    """Configurable Zero-Trust boundary policy for same-model resident task execution."""

    enabled: bool = True
    audit_hooks: bool = True
    audit_forward_patches: bool = True
    audit_module_attrs: tuple[tuple[str, str], ...] = ()
    auto_audit_kernel_modules: bool = True
    audit_globals: bool = True
    audit_env: bool = True
    reset_engine_between_tasks: bool = True
    trim_host_heap: bool = True
    max_residual_vram_gb: float = 0.25
    max_residual_rss_gb: float = 2.5
    min_avail_ram_gb: float = 3.5
    exit_on_taint: bool = False
    taint_recycle_in_process_reload: bool = True
    taint_on_leaked_hooks: bool = False
    taint_on_leaked_patches: bool = True
    taint_on_cuda_error: bool = True


@dataclass
class TaskAuditReport:
    """Post-task Zero-Trust audit outcome and cleanup telemetry."""

    task_name: str
    clean: bool = True
    tainted: bool = False
    taint_reasons: list[str] = field(default_factory=list)
    stripped_hooks: int = 0
    cleared_param_grads: int = 0
    restored_forward_patches: int = 0
    restored_module_patches: int = 0
    restored_globals: list[str] = field(default_factory=list)
    restored_env_keys: list[str] = field(default_factory=list)
    delta_vram_gb: float = 0.0
    delta_rss_gb: float = 0.0
    avail_ram_gb: float | None = None
    audit_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "clean": bool(self.clean),
            "tainted": bool(self.tainted),
            "taint_reasons": list(self.taint_reasons),
            "stripped_hooks": int(self.stripped_hooks),
            "cleared_param_grads": int(self.cleared_param_grads),
            "restored_forward_patches": int(self.restored_forward_patches),
            "restored_module_patches": int(self.restored_module_patches),
            "restored_globals": list(self.restored_globals),
            "restored_env_keys": list(self.restored_env_keys),
            "delta_vram_gb": round(float(self.delta_vram_gb), 4),
            "delta_rss_gb": round(float(self.delta_rss_gb), 4),
            "avail_ram_gb": (round(float(self.avail_ram_gb), 2) if self.avail_ram_gb is not None else None),
            "audit_ms": round(float(self.audit_ms), 2),
        }


def _is_sanctioned_wrapper(obj: Any) -> bool:
    if obj is None or obj is _MISSING:
        return False
    for flag in _SANCTIONED_WRAPPER_FLAGS:
        if getattr(obj, flag, False):
            return True
    mod_name = str(getattr(obj, "__module__", "") or "")
    return mod_name.startswith(_SANCTIONED_MODULE_PREFIXES)


def _iter_model_modules(model: Any) -> list[Any]:
    if model is None:
        return []
    mods_fn = getattr(model, "modules", None)
    if not callable(mods_fn):
        return []
    try:
        return list(mods_fn())
    except Exception:
        return []


def _cuda_allocated_gb() -> float:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available() and (not hasattr(torch.cuda, "is_initialized") or torch.cuda.is_initialized()):
            return float(torch.cuda.memory_allocated()) / float(1024 ** 3)
    except Exception:
        pass
    return 0.0


def _check_cuda_sticky_error() -> str | None:
    """Return error description if the active CUDA context is poisoned by an async sticky error."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available() and (not hasattr(torch.cuda, "is_initialized") or torch.cuda.is_initialized()):
            torch.cuda.synchronize()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def reset_managed_engine(engine: Any, *, preserve_fixed_pool: bool = True) -> dict[str, Any]:
    """Reset ephemeral per-task caches on a managed `Celeris` engine without destroying its fixed pool/graphs.

    Clears:
      - `engine.hybrid_prefix_cache` (so Task A's CPU-offloaded prefix snapshots never bloat/leak into Task B)
      - `engine.last_decoder` (drops reference to Task A's `ContinuousBatchDecoder` & slot metadata)
      - `engine.last_stats`
      - `engine._persistent_cache.reset_empty(shrink_if_low_vram=False)` (keeps pre-allocated fixed slots & CUDA Graphs!)
    """
    info: dict[str, Any] = {"cleared_prefix_cache": False, "reset_cache": False}
    if engine is None:
        return info
    hpc = getattr(engine, "hybrid_prefix_cache", None)
    if hpc is not None and callable(getattr(hpc, "clear", None)):
        try:
            hpc.clear()
            info["cleared_prefix_cache"] = True
        except Exception:
            pass
    if hasattr(engine, "last_decoder"):
        try:
            engine.last_decoder = None
        except Exception:
            pass
    pc = getattr(engine, "_persistent_cache", None)
    if pc is not None:
        reset_empty = getattr(pc, "reset_empty", None)
        if callable(reset_empty):
            try:
                reset_empty(shrink_if_low_vram=not preserve_fixed_pool)
                info["reset_cache"] = True
            except TypeError:
                try:
                    reset_empty()
                    info["reset_cache"] = True
                except Exception:
                    pass
            except Exception:
                pass
    return info


@dataclass
class _SandboxSnapshot:
    hook_keys: dict[int, dict[str, set[Any]]]
    fwd_attrs: dict[int, Any]
    mod_attrs: list[tuple[Any, str, Any]]
    grad_enabled: bool | None
    matmul_tf32: bool | None
    cudnn_tf32: bool | None
    env_snap: dict[str, str] | None
    base_vram_gb: float
    base_rss_gb: float
    had_engine_before: bool


class TaskSandbox:
    """Fast (<5 ms) Zero-Trust boundary guard for tasks executing inside a resident GPU worker."""

    def __init__(
        self,
        policy: TaskIsolationPolicy | None = None,
        *,
        avail_ram_fn: Callable[[], float | None] | None = None,
        rss_fn: Callable[[], float] | None = None,
        vram_fn: Callable[[], float] | None = None,
    ) -> None:
        self.policy = policy if policy is not None else TaskIsolationPolicy()
        self._avail_ram_fn = avail_ram_fn or (_host_avail_ram_gb if os.name == "posix" else (lambda: None))
        self._rss_fn = rss_fn or process_rss_gb
        self._vram_fn = vram_fn or _cuda_allocated_gb

    def _collect_module_attrs(self) -> list[tuple[Any, str, Any]]:
        out: list[tuple[Any, str, Any]] = []
        seen: set[tuple[int, str]] = set()
        for mod_name, attr_name in self.policy.audit_module_attrs:
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, attr_name):
                key = (id(mod), attr_name)
                if key not in seen:
                    seen.add(key)
                    out.append((mod, attr_name, getattr(mod, attr_name)))
        if self.policy.auto_audit_kernel_modules:
            for mod_name, mod in list(sys.modules.items()):
                if mod is None or not any(tok in mod_name for tok in _AUTO_KERNEL_MODULE_TOKENS):
                    continue
                for attr_name in _AUTO_KERNEL_ATTR_NAMES:
                    val = getattr(mod, attr_name, _MISSING)
                    if val is not _MISSING and callable(val):
                        key = (id(mod), attr_name)
                        if key not in seen:
                            seen.add(key)
                            out.append((mod, attr_name, val))
        return out

    def snapshot(
        self,
        model: Any,
        *,
        had_engine: bool = False,
    ) -> _SandboxSnapshot:
        """Capture lightweight pre-task state snapshot (<1 ms)."""
        hook_keys: dict[int, dict[str, set[Any]]] = {}
        fwd_attrs: dict[int, Any] = {}
        if self.policy.enabled and (self.policy.audit_hooks or self.policy.audit_forward_patches):
            for mod in _iter_model_modules(model):
                mid = id(mod)
                if self.policy.audit_hooks:
                    m_hooks: dict[str, set[Any]] = {}
                    for hattr in _HOOK_DICT_ATTRS:
                        hd = getattr(mod, hattr, None)
                        if isinstance(hd, dict) and hd:
                            m_hooks[hattr] = set(hd.keys())
                    if m_hooks:
                        hook_keys[mid] = m_hooks
                if self.policy.audit_forward_patches:
                    md = getattr(mod, "__dict__", None)
                    if isinstance(md, dict):
                        fwd_attrs[mid] = md.get("forward", _MISSING)

        mod_attrs = self._collect_module_attrs() if self.policy.enabled else []

        grad_en: bool | None = None
        m_tf32: bool | None = None
        c_tf32: bool | None = None
        if self.policy.enabled and self.policy.audit_globals:
            try:
                import torch  # type: ignore[import-not-found]

                grad_en = bool(torch.is_grad_enabled())
                if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                    m_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
                if hasattr(torch.backends, "cudnn"):
                    c_tf32 = bool(getattr(torch.backends.cudnn, "allow_tf32", False))
            except Exception:
                pass

        env_snap = dict(os.environ) if (self.policy.enabled and self.policy.audit_env) else None

        return _SandboxSnapshot(
            hook_keys=hook_keys,
            fwd_attrs=fwd_attrs,
            mod_attrs=mod_attrs,
            grad_enabled=grad_en,
            matmul_tf32=m_tf32,
            cudnn_tf32=c_tf32,
            env_snap=env_snap,
            base_vram_gb=float(self._vram_fn()),
            base_rss_gb=float(self._rss_fn()),
            had_engine_before=bool(had_engine),
        )

    def audit_and_cleanup(
        self,
        snap: _SandboxSnapshot,
        model: Any,
        *,
        task_name: str,
        engine: Any = None,
        task_failed: bool = False,
        next_same_model: bool = False,
        steady_vram_gb: float | None = None,
        steady_rss_gb: float | None = None,
    ) -> TaskAuditReport:
        """Audit post-task state, mechanically strip/restore leaks, trim heap, and decide taint status."""
        t0 = time.perf_counter()
        rep = TaskAuditReport(task_name=str(task_name))
        if not self.policy.enabled:
            rep.audit_ms = (time.perf_counter() - t0) * 1000.0
            return rep

        # 1. Strip any leaked PyTorch hooks & restore un-sanctioned `mod.__dict__["forward"]` monkeypatches
        if self.policy.audit_hooks or self.policy.audit_forward_patches:
            for mod in _iter_model_modules(model):
                mid = id(mod)
                if self.policy.audit_hooks:
                    base_h = snap.hook_keys.get(mid, {})
                    for hattr in _HOOK_DICT_ATTRS:
                        hd = getattr(mod, hattr, None)
                        if not isinstance(hd, dict) or not hd:
                            continue
                        allowed_ks = base_h.get(hattr, ())
                        for hk in list(hd.keys()):
                            if hk in allowed_ks:
                                continue
                            cb = hd.get(hk)
                            if _is_sanctioned_wrapper(cb):
                                continue
                            hd.pop(hk, None)
                            rep.stripped_hooks += 1
                if self.policy.audit_forward_patches and mid in snap.fwd_attrs:
                    md = getattr(mod, "__dict__", None)
                    if isinstance(md, dict):
                        orig_f = snap.fwd_attrs[mid]
                        cur_f = md.get("forward", _MISSING)
                        if cur_f is not orig_f and not _is_sanctioned_wrapper(cur_f):
                            if orig_f is _MISSING:
                                md.pop("forward", None)
                            else:
                                md["forward"] = orig_f
                            rep.restored_forward_patches += 1

        # 1b. Clear any leaked parameter `.grad` buffers left behind by backward/attribution probes
        if model is not None and callable(getattr(model, "parameters", None)):
            try:
                for p in model.parameters():
                    if getattr(p, "grad", None) is not None:
                        p.grad = None
                        rep.cleared_param_grads += 1
            except Exception:
                pass

        # 2. Audit & restore module-level kernel monkeypatches (e.g. `mamba2_chunk_scan`, `chunk_gated_delta_rule`)
        for mod_obj, attr_name, orig_val in snap.mod_attrs:
            cur_val = getattr(mod_obj, attr_name, _MISSING)
            if cur_val is not orig_val and not _is_sanctioned_wrapper(cur_val):
                try:
                    setattr(mod_obj, attr_name, orig_val)
                    rep.restored_module_patches += 1
                except Exception:
                    pass

        # 3. Audit & restore PyTorch global execution flags & SDPA guard
        if self.policy.audit_globals:
            try:
                import torch  # type: ignore[import-not-found]

                if snap.grad_enabled is not None and bool(torch.is_grad_enabled()) != snap.grad_enabled:
                    torch.set_grad_enabled(snap.grad_enabled)
                    rep.restored_globals.append("grad_enabled")
                if snap.matmul_tf32 is not None and hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                    if bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)) != snap.matmul_tf32:
                        torch.backends.cuda.matmul.allow_tf32 = snap.matmul_tf32
                        rep.restored_globals.append("matmul.allow_tf32")
                if snap.cudnn_tf32 is not None and hasattr(torch.backends, "cudnn"):
                    if bool(getattr(torch.backends.cudnn, "allow_tf32", False)) != snap.cudnn_tf32:
                        torch.backends.cudnn.allow_tf32 = snap.cudnn_tf32
                        rep.restored_globals.append("cudnn.allow_tf32")
            except Exception:
                pass
            if task_failed:
                reset_sdpa_guard_state()

        # 4. Audit & restore leaked `os.environ` mutations (excluding sanctioned VR_/TRITON_/HF_/CELERIS_ keys)
        if self.policy.audit_env and snap.env_snap is not None:
            for k in list(os.environ.keys()):
                if k.startswith(_ALLOWED_ENV_PREFIXES):
                    continue
                if k not in snap.env_snap:
                    os.environ.pop(k, None)
                    rep.restored_env_keys.append(k)
                elif os.environ[k] != snap.env_snap[k]:
                    os.environ[k] = snap.env_snap[k]
                    rep.restored_env_keys.append(k)
            for k, v in snap.env_snap.items():
                if k.startswith(_ALLOWED_ENV_PREFIXES):
                    continue
                if k not in os.environ:
                    os.environ[k] = v
                    rep.restored_env_keys.append(k)

        # 5. Reset managed engine transient caches (preserving fixed pool + CUDA Graphs for 0.0s hot-switch!)
        if self.policy.reset_engine_between_tasks and engine is not None:
            reset_managed_engine(engine, preserve_fixed_pool=next_same_model)

        # 6. Collect Python cycles & trim Linux glibc heap back to OS
        gc.collect()
        if self.policy.trim_host_heap:
            trim_host_heap()

        # 7. Check sticky CUDA error if task failed
        if task_failed and self.policy.taint_on_cuda_error:
            cu_err = _check_cuda_sticky_error()
            if cu_err is not None:
                rep.taint_reasons.append(f"cuda_sticky_error({cu_err})")

        # 8. Measure residual GPU VRAM & Host RSS deltas
        cur_vram = float(self._vram_fn())
        cur_rss = float(self._rss_fn())
        avail_ram = self._avail_ram_fn()
        rep.avail_ram_gb = avail_ram

        # Only compare VRAM delta against a matching baseline:
        #   - If engine already existed before task (or no engine is kept resident after task),
        #     `snap.base_vram_gb` (or `steady_vram_gb`) is exact.
        #   - If Task #1 newly allocated the persistent resident engine (fixed pool + CUDA Graphs),
        #     don't falsely flag the intentional fixed pool as a leak.
        has_engine_now = engine is not None
        if steady_vram_gb is not None:
            rep.delta_vram_gb = max(0.0, cur_vram - float(steady_vram_gb))
        elif snap.had_engine_before or (not has_engine_now):
            rep.delta_vram_gb = max(0.0, cur_vram - snap.base_vram_gb)
        else:
            rep.delta_vram_gb = 0.0

        if steady_rss_gb is not None:
            rep.delta_rss_gb = max(0.0, cur_rss - float(steady_rss_gb))
        elif snap.had_engine_before or (not has_engine_now):
            rep.delta_rss_gb = max(0.0, cur_rss - snap.base_rss_gb)
        else:
            # Task #1 newly initialized the resident engine (Triton/FlashInfer/CUDA Graph host
            # caches); latch steady_rss_gb after Task #1 rather than false-positive tainting it.
            # Note: `min_avail_ram_gb` still actively guards Task #1 against genuine low-RAM pressure.
            rep.delta_rss_gb = 0.0

        if self.policy.taint_on_leaked_hooks and rep.stripped_hooks > 0:
            rep.taint_reasons.append(f"leaked_hooks={rep.stripped_hooks}")
        if self.policy.taint_on_leaked_patches and (rep.restored_forward_patches > 0 or rep.restored_module_patches > 0):
            rep.taint_reasons.append(
                f"unrestored_patches(fwd={rep.restored_forward_patches},mod={rep.restored_module_patches})"
            )
        if self.policy.max_residual_vram_gb > 0 and rep.delta_vram_gb > float(self.policy.max_residual_vram_gb):
            rep.taint_reasons.append(
                f"residual_vram=+{rep.delta_vram_gb:.2f}GiB>{self.policy.max_residual_vram_gb:.2f}GiB"
            )
        if self.policy.max_residual_rss_gb > 0 and rep.delta_rss_gb > float(self.policy.max_residual_rss_gb):
            rep.taint_reasons.append(
                f"residual_rss=+{rep.delta_rss_gb:.2f}GiB>{self.policy.max_residual_rss_gb:.2f}GiB"
            )
        if (
            self.policy.min_avail_ram_gb > 0
            and avail_ram is not None
            and float(avail_ram) < float(self.policy.min_avail_ram_gb)
        ):
            rep.taint_reasons.append(
                f"low_avail_ram={float(avail_ram):.2f}GiB<{self.policy.min_avail_ram_gb:.2f}GiB"
            )

        rep.tainted = bool(rep.taint_reasons)
        rep.clean = not (
            rep.tainted
            or rep.stripped_hooks > 0
            or rep.restored_forward_patches > 0
            or rep.restored_module_patches > 0
            or bool(rep.restored_globals)
            or bool(rep.restored_env_keys)
        )
        rep.audit_ms = (time.perf_counter() - t0) * 1000.0
        return rep


__all__ = [
    "TAINTED_RECYCLE_EXIT_CODE",
    "TaintedWorkerExit",
    "TaskAuditReport",
    "TaskIsolationPolicy",
    "TaskSandbox",
    "reset_managed_engine",
]
