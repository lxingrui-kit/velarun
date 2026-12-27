"""Lazy-torch worker helpers: FlashAttention/SDPA guard, model loading, left-padding & auto-VRAM batching.

This module imports `torch` / `transformers` lazily so `velarun` remains zero-mandatory-dependency.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import importlib
import os
import re
import sys
import time
from typing import Any, Callable, Sequence

FLASH_ATTN_EXIT_CODE = 86

_SDPA_EVICTION_TOKENS = (
    "no available kernel",
    "scaled_dot_product_attention",
    "flash attention",
    "flash_attention",
    "efficient attention",
    "cudnn attention",
    "sdpbackend",
    "sdp kernel",
)

_REMOTE_CODE_REQUIRED_MARKERS = (
    "trust_remote_code",
    "does not recognize this architecture",
    "unrecognized model",
    "custom code",
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

_ACTIVE_SDPA_ALLOW_EFFICIENT_UNMASKED: bool = False
_ACTIVE_SDPA_ALLOW_MATH_FALLBACK: bool = False
_DXGI_BASELINE_NONLOCAL_GB: float | None = None
_WDDM_GUARD_APPLIED: dict[int, float] = {}
_LIBC_MALLOC_TRIM: Any = None
_LIBC_MALLOC_TRIM_PROBED: bool = False


def trim_host_heap() -> bool:
    """Ask Linux `glibc` (`malloc_trim(0)`) to return freed heap pages immediately to the OS.

    Prevents fragmented multi-GB CPU tensor/cache frees (e.g. 1-2 MiB recurrent state caches
    caught under glibc's dynamic 32 MiB `M_MMAP_THRESHOLD` ratchet) from staying permanently
    pinned in process RSS across tasks or model switches. Safe no-op on non-Linux platforms.
    """
    global _LIBC_MALLOC_TRIM, _LIBC_MALLOC_TRIM_PROBED
    if not sys.platform.startswith("linux"):
        return False
    if not _LIBC_MALLOC_TRIM_PROBED:
        _LIBC_MALLOC_TRIM_PROBED = True
        try:
            libc = ctypes.CDLL("libc.so.6")
            fn = getattr(libc, "malloc_trim", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _LIBC_MALLOC_TRIM = fn
        except Exception:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is None:
        return False
    try:
        return bool(_LIBC_MALLOC_TRIM(0))
    except Exception:
        return False


def process_rss_gb(pid: int | None = None) -> float:
    """Return current (or `pid`) process resident Host RAM (RSS) in GiB with zero external deps."""
    target_pid = os.getpid() if pid is None else int(pid)
    if target_pid <= 0:
        return 0.0
    if sys.platform.startswith("linux"):
        status_p = "/proc/self/status" if pid is None else f"/proc/{target_pid}/status"
        try:
            with open(status_p, encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    if ln.startswith("VmRSS:"):
                        return round(int(ln.split()[1]) / (1024.0 * 1024.0), 4)
        except (OSError, ValueError, IndexError):
            pass
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class _PMC_EX(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

            close_needed = False
            if pid is None or target_pid == os.getpid():
                handle = k32.GetCurrentProcess()
            else:
                handle = k32.OpenProcess(0x1000 | 0x0010, False, target_pid)
                if not handle:
                    handle = k32.OpenProcess(0x1000, False, target_pid)
                close_needed = bool(handle)
            if handle:
                try:
                    pmc = _PMC_EX()
                    pmc.cb = ctypes.sizeof(pmc)
                    if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                        return round(float(pmc.WorkingSetSize) / float(1024 ** 3), 4)
                finally:
                    if close_needed:
                        k32.CloseHandle(handle)
        except Exception:
            pass
    try:
        import psutil  # type: ignore[import-not-found]

        return round(float(psutil.Process(target_pid).memory_info().rss) / float(1024 ** 3), 4)
    except Exception:
        return 0.0


def enforce_wddm_vram_guard(
    device: Any = 0,
    max_frac: float = 0.86,
    reserve_gb: float = 0.8,
    *,
    force: bool = False,
) -> float | None:
    """Cap PyTorch per-process CUDA memory fraction on Windows WDDM before PCIe shared-RAM spill.

    On Windows WDDM, exceeding physical dedicated VRAM silently spills tensors over PCIe into
    Shared System RAM (10x-40x slowdown or TDR reset) instead of raising `OutOfMemoryError`.
    Setting `torch.cuda.set_per_process_memory_fraction(...)` forces a clean recoverable CUDA OOM
    so `EvalBatchClient.handle_batch_oom()` can step down safely.

    No-op on POSIX unless `force=True`. Respects `VR_WDDM_VRAM_FRAC` / `VR_WDDM_SAFE_VRAM_FRAC`
    (set to `"0"` or `"off"` to opt out). Returns the applied fraction or `None`.
    """
    if os.name != "nt" and not force:
        return None
    env_raw = (
        os.environ.get("VR_WDDM_VRAM_FRAC", "").strip()
        or os.environ.get("VR_WDDM_SAFE_VRAM_FRAC", "").strip()
    )
    eff_frac = float(max_frac)
    if env_raw:
        if env_raw.lower() in ("0", "off", "false", "none", "disable"):
            return None
        try:
            env_f = float(env_raw)
            if 0.1 <= env_f <= 1.0 and abs(float(max_frac) - 0.86) < 1e-6:
                eff_frac = env_f
        except ValueError:
            pass

    torch = _import_torch()
    if torch is None or not torch.cuda.is_available():
        return None

    dev_idx = 0
    if isinstance(device, int):
        dev_idx = int(device)
    elif hasattr(device, "type"):
        if str(getattr(device, "type", "")).lower() != "cuda":
            return None
        idx_attr = getattr(device, "index", None)
        dev_idx = int(idx_attr) if idx_attr is not None else int(torch.cuda.current_device())
    elif isinstance(device, str):
        s = device.strip().lower()
        if not s.startswith("cuda"):
            return None
        if ":" in s:
            try:
                dev_idx = int(s.split(":", 1)[1])
            except ValueError:
                dev_idx = int(torch.cuda.current_device())
        else:
            dev_idx = int(torch.cuda.current_device())

    try:
        props = torch.cuda.get_device_properties(dev_idx)
        total_gb = float(props.total_memory) / float(1024 ** 3)
    except Exception:
        total_gb = 0.0

    frac_from_reserve = (
        max(0.25, (total_gb - max(0.0, float(reserve_gb))) / total_gb)
        if total_gb > 0.0
        else eff_frac
    )
    chosen = round(max(0.25, min(0.98, min(eff_frac, frac_from_reserve))), 4)
    try:
        torch.cuda.set_per_process_memory_fraction(chosen, dev_idx)
        _WDDM_GUARD_APPLIED[dev_idx] = chosen
        return chosen
    except Exception:
        return None


def check_wddm_spill(
    *,
    baseline_nonlocal_gb: float | None = None,
    spill_threshold_gb: float = 0.25,
) -> dict[str, Any]:
    """Query Windows DXGI WDDM dedicated vs shared (non-local) process VRAM in ~8 us."""
    global _DXGI_BASELINE_NONLOCAL_GB
    from velarun.scheduler._nvml import dxgi_query_process_vram

    info = dxgi_query_process_vram()
    if info is None:
        return {
            "available": False,
            "spilled": False,
            "local_gb": 0.0,
            "budget_gb": 0.0,
            "nonlocal_gb": 0.0,
            "nonlocal_delta_gb": 0.0,
            "baseline_nonlocal_gb": 0.0,
        }
    local_gb, budget_gb, nonlocal_gb = info
    if baseline_nonlocal_gb is not None:
        base = float(baseline_nonlocal_gb)
    else:
        if _DXGI_BASELINE_NONLOCAL_GB is None or nonlocal_gb < _DXGI_BASELINE_NONLOCAL_GB:
            _DXGI_BASELINE_NONLOCAL_GB = nonlocal_gb
        base = float(_DXGI_BASELINE_NONLOCAL_GB)
    delta_gb = max(0.0, round(nonlocal_gb - base, 4))
    thresh = max(0.0, float(spill_threshold_gb))
    spilled = (delta_gb > thresh) or (
        budget_gb > 0.0 and local_gb > budget_gb * 0.98 and nonlocal_gb > thresh
    )
    return {
        "available": True,
        "spilled": bool(spilled),
        "local_gb": local_gb,
        "budget_gb": budget_gb,
        "nonlocal_gb": nonlocal_gb,
        "nonlocal_delta_gb": delta_gb,
        "baseline_nonlocal_gb": round(base, 4),
    }


class FlashAttentionEvictedError(RuntimeError):
    """Raised when CUDA SDPA falls back out of Flash/fused kernels into O(L^2) math attention."""


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError:
        return None


def _allow_math_sdpa_env() -> bool:
    return os.environ.get("VR_ALLOW_MATH_SDPA") == "1"


def _is_cuda_device(device: Any) -> bool:
    torch = _import_torch()
    return (
        torch is not None
        and getattr(device, "type", None) == "cuda"
        and bool(torch.cuda.is_available())
    )


def _allowed_sdpa_backends(allow_efficient: bool) -> list[Any]:
    from torch.nn.attention import SDPBackend  # type: ignore[import-not-found]

    backends = [SDPBackend.FLASH_ATTENTION]
    cudnn_b = getattr(SDPBackend, "CUDNN_ATTENTION", None)
    if cudnn_b is not None:
        backends.append(cudnn_b)
    if allow_efficient:
        eff_b = getattr(SDPBackend, "EFFICIENT_ATTENTION", None)
        if eff_b is not None:
            backends.append(eff_b)
    return backends


def _looks_sdpa_rejection(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if "out of memory" in msg or "cudaerrormemoryallocation" in msg:
        return False
    return any(tok in msg for tok in _SDPA_EVICTION_TOKENS)


def model_sdpa_head_dims(cfg: Any) -> tuple[int, int, int, int]:
    """Return `(h_q, h_kv, d_k, d_v)`, accounting for MLA models where `d_k != d_v`."""
    h_q = max(1, int(getattr(cfg, "num_attention_heads", 8)))
    h_kv = max(1, int(getattr(cfg, "num_key_value_heads", h_q)))
    qk_nope = int(getattr(cfg, "qk_nope_head_dim", 0) or 0)
    qk_rope = int(getattr(cfg, "qk_rope_head_dim", 0) or 0)
    if qk_nope > 0 and qk_rope > 0:
        d_k = qk_nope + qk_rope
        d_v = int(getattr(cfg, "v_head_dim", None) or d_k)
    else:
        d_k = int(
            getattr(cfg, "head_dim", None)
            or (int(getattr(cfg, "hidden_size", h_q * 64)) // h_q)
        )
        d_v = d_k
    return h_q, h_kv, d_k, d_v


def reset_sdpa_guard_state() -> None:
    """Reset process-global SDPA guard probe flags cleanly across resident model switches."""
    global _ACTIVE_SDPA_ALLOW_EFFICIENT_UNMASKED, _ACTIVE_SDPA_ALLOW_MATH_FALLBACK
    _ACTIVE_SDPA_ALLOW_EFFICIENT_UNMASKED = False
    _ACTIVE_SDPA_ALLOW_MATH_FALLBACK = False


def probe_cuda_flash_attn(model: Any, device: Any) -> str:
    """Verify at startup that CUDA SDPA dispatches to Flash/cuDNN (unmasked) and fused (masked) kernels.

    Fails fast with `FlashAttentionEvictedError` instead of silently burning GPU compute in O(L^2)
    math SDPA. Supports MLA models (`d_k != d_v`) by falling back to `EFFICIENT_ATTENTION` before math.
    Bypass with `VR_ALLOW_MATH_SDPA=1` when debugging.
    """
    global _ACTIVE_SDPA_ALLOW_EFFICIENT_UNMASKED, _ACTIVE_SDPA_ALLOW_MATH_FALLBACK
    _ACTIVE_SDPA_ALLOW_EFFICIENT_UNMASKED = False
    _ACTIVE_SDPA_ALLOW_MATH_FALLBACK = False

    if not _is_cuda_device(device):
        return "cpu"
    if _allow_math_sdpa_env():
        print("[flash-guard] WARN: ALLOW_MATH_SDPA=1 -> FlashAttention guard bypassed", flush=True)
        return "bypassed"

    torch = _import_torch()
    cfg = getattr(model, "config", None)
    attn_impl = str(getattr(cfg, "_attn_implementation", "") or "").lower()
    if attn_impl not in ("sdpa", "flash_attention_2"):
        raise FlashAttentionEvictedError(
            f"[FLASH_ATTN_GUARD] Model loaded with attn_implementation={attn_impl!r} "
            f"(expected 'sdpa' or 'flash_attention_2'); aborting to avoid O(L^2) eager/math attention."
        )
    if attn_impl == "flash_attention_2":
        print("[flash-guard] Model uses native flash_attention_2 backend", flush=True)
        return "flash_attention_2"

    from torch.nn.attention import sdpa_kernel  # type: ignore[import-not-found]

    p0 = next(model.parameters(), None)
    dtype = p0.dtype if (p0 is not None and p0.is_floating_point()) else torch.bfloat16
    if dtype not in (torch.float16, torch.bfloat16):
        raise FlashAttentionEvictedError(
            f"[FLASH_ATTN_GUARD] Model dtype={dtype} is incompatible with FlashAttention (requires fp16/bf16)."
        )
    h_q, h_kv, d_k, d_v = model_sdpa_head_dims(cfg)
    unequal_kv_dim = d_k != d_v
    wide_head_dim = max(d_k, d_v) > 128
    gqa_kw = {"enable_gqa": True} if (h_q != h_kv) else {}

    def _run_probes(allow_eff_unmasked: bool) -> None:
        eff_hkv = h_q if allow_eff_unmasked else h_kv
        eff_gqa_kw = {"enable_gqa": True} if (h_q != eff_hkv) else {}
        with torch.no_grad():
            q_pre = torch.zeros((1, h_q, 128, d_k), dtype=dtype, device=device)
            k_pre = torch.zeros((1, eff_hkv, 128, d_k), dtype=dtype, device=device)
            v_pre = torch.zeros((1, eff_hkv, 128, d_v), dtype=dtype, device=device)
            try:
                with sdpa_kernel(_allowed_sdpa_backends(allow_efficient=allow_eff_unmasked)):
                    torch.nn.functional.scaled_dot_product_attention(
                        q_pre, k_pre, v_pre, attn_mask=None, dropout_p=0.0, is_causal=True, **eff_gqa_kw
                    )
            except RuntimeError as exc:
                raise FlashAttentionEvictedError(
                    f"[FLASH_ATTN_GUARD] Startup probe failed on unmasked causal prefill "
                    f"(dtype={dtype}, Hq={h_q}, Hkv={eff_hkv}, Dk={d_k}, Dv={d_v}): {exc}"
                ) from exc

            q_dec = torch.zeros((1, h_q, 1, d_k), dtype=dtype, device=device)
            try:
                with sdpa_kernel(_allowed_sdpa_backends(allow_efficient=allow_eff_unmasked)):
                    torch.nn.functional.scaled_dot_product_attention(
                        q_dec, k_pre, v_pre, attn_mask=None, dropout_p=0.0, is_causal=False, **eff_gqa_kw
                    )
            except RuntimeError as exc:
                raise FlashAttentionEvictedError(
                    f"[FLASH_ATTN_GUARD] Startup probe failed on unmasked single-token decode "
                    f"(dtype={dtype}, Hq={h_q}, Hkv={eff_hkv}, Dk={d_k}, Dv={d_v}): {exc}"
                ) from exc

            q_m = torch.zeros((1, h_q, 64, d_k), dtype=dtype, device=device)
            k_m = torch.zeros((1, h_q, 64, d_k), dtype=dtype, device=device)
            v_m = torch.zeros((1, h_q, 64, d_v), dtype=dtype, device=device)
            m_bool = torch.ones((1, 1, 64, 64), dtype=torch.bool, device=device)
            try:
                with sdpa_kernel(_allowed_sdpa_backends(allow_efficient=True)):
                    torch.nn.functional.scaled_dot_product_attention(
                        q_m, k_m, v_m, attn_mask=m_bool, dropout_p=0.0, is_causal=False
                    )
            except RuntimeError as exc:
                raise FlashAttentionEvictedError(
                    f"[FLASH_ATTN_GUARD] Startup probe failed on masked 8-aligned prefill "
                    f"(dtype={dtype}, Hq={h_q}, Dk={d_k}, Dv={d_v}): {exc}"
                ) from exc

    if not unequal_kv_dim and not wide_head_dim:
        _run_probes(allow_eff_unmasked=False)
        print(
            f"[flash-guard] CUDA SDPA verified (dtype={dtype}, Hq={h_q}, Hkv={h_kv}, D={d_k}: "
            f"unmasked=FLASH/CUDNN, masked=FUSED, MATH=BANNED)",
            flush=True,
        )
        return "sdpa_verified"

    try:
        _run_probes(allow_eff_unmasked=False)
        tag = "MLA" if unequal_kv_dim else f"wide-head D={d_k}"
        print(
            f"[flash-guard] CUDA SDPA verified for {tag} (dtype={dtype}, Hq={h_q}, Hkv={h_kv}, "
            f"Dk={d_k}, Dv={d_v}: unmasked=FLASH/CUDNN, masked=FUSED, MATH=BANNED)",
            flush=True,
        )
        return "sdpa_verified"
    except FlashAttentionEvictedError:
        pass

    try:
        _run_probes(allow_eff_unmasked=True)
        _ACTIVE_SDPA_ALLOW_EFFICIENT_UNMASKED = True
        tag = "unequal-dim MLA" if unequal_kv_dim else f"wide-head D={d_k}>128"
        print(
            f"[flash-guard] CUDA SDPA verified for {tag} (dtype={dtype}, Hq={h_q}, Hkv={h_kv}, "
            f"Dk={d_k}, Dv={d_v}: unmasked+masked=FUSED/EFFICIENT, MATH=BANNED)",
            flush=True,
        )
        return "sdpa_verified_efficient_mla" if unequal_kv_dim else "sdpa_verified_efficient_wide_head"
    except FlashAttentionEvictedError as exc:
        if not unequal_kv_dim:
            raise
        _ACTIVE_SDPA_ALLOW_MATH_FALLBACK = True
        print(
            f"[flash-guard] WARN: unequal-dim MLA (Dk={d_k} != Dv={d_v}) unsupported by fused SDPA on this GPU "
            f"({exc}); enabling MATH SDPA fallback for this MLA model only",
            flush=True,
        )
        return "sdpa_math_fallback_mla"


@contextlib.contextmanager
def flash_attn_guard(device: Any, *, allow_efficient: bool = False, phase: str = "") -> Any:
    """Forbid PyTorch SDPA from silently falling back to O(L^2) MATH attention on CUDA."""
    if (
        (not _is_cuda_device(device))
        or _allow_math_sdpa_env()
        or _ACTIVE_SDPA_ALLOW_MATH_FALLBACK
    ):
        yield
        return

    from torch.nn.attention import sdpa_kernel  # type: ignore[import-not-found]

    eff_allow = bool(allow_efficient or _ACTIVE_SDPA_ALLOW_EFFICIENT_UNMASKED)
    mode = "FLASH/CUDNN/EFFICIENT (no MATH)" if eff_allow else "FLASH/CUDNN only"
    backends = _allowed_sdpa_backends(allow_efficient=eff_allow)
    try:
        with sdpa_kernel(backends):
            yield
    except RuntimeError as exc:
        if _looks_sdpa_rejection(exc):
            raise FlashAttentionEvictedError(
                f"[FLASH_ATTN_GUARD] Evicted from {mode} in phase={phase!r}: {exc}"
            ) from exc
        raise


def preimport_dynamo_and_generation() -> None:
    """Pre-import `torch._dynamo`, `torch.compiler`, and `GenerationMixin` outside any `meta` context."""
    for mod_name in ("torch._dynamo", "torch.compiler", "transformers.generation"):
        try:
            importlib.import_module(mod_name)
        except ImportError:
            pass
    try:
        from transformers.generation import GenerationMixin  # noqa: F401
    except ImportError:
        pass


def load_with_native_preferred(loader_fn: Callable[..., Any], load_source: str, **kwargs: Any) -> Any:
    """Try `trust_remote_code=False` first; fall back to `True` only for unrecognized custom architectures."""
    preimport_dynamo_and_generation()
    try:
        return loader_fn(load_source, trust_remote_code=False, **kwargs)
    except (ValueError, KeyError) as exc:
        msg = str(exc).lower()
        if any(m in msg for m in _REMOTE_CODE_REQUIRED_MARKERS):
            return loader_fn(load_source, trust_remote_code=True, **kwargs)
        raise


def load_frozen_base_model(
    model_repo: str,
    device: Any,
    *,
    verify_flash_attn: bool = True,
    resolve_path_fn: Callable[[str], str] | None = None,
    **model_kwargs: Any,
) -> tuple[Any, Any]:
    """Load an eval-mode frozen CausalLM + left-padded tokenizer with optional FlashAttention probe."""
    if str(getattr(device, "type", device)).lower().startswith("cuda"):
        from velarun.worker.batch_client import verify_scheduler_handshake

        verify_scheduler_handshake(require_eval_ctrl=False, device=device, context="load_frozen_base_model")
    torch = _import_torch()
    if torch is None:
        raise RuntimeError("torch is required for load_frozen_base_model")
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    load_source = model_repo
    if isinstance(model_repo, str) and not os.path.isdir(model_repo) and _REPO_ID_RE.match(model_repo):
        if resolve_path_fn is not None:
            load_source = resolve_path_fn(model_repo)
        else:
            from velarun.models import resolve_model_path

            load_source = resolve_model_path(model_repo)

    tok = load_with_native_preferred(AutoTokenizer.from_pretrained, load_source)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    dev = torch.device(device)
    if dev.type == "cuda" and os.name == "nt":
        enforce_wddm_vram_guard(dev)
    dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if dev.type == "cuda" else torch.float32)
    )
    kw = dict(model_kwargs)
    kw.setdefault("torch_dtype", dtype)
    _loader_cls: Any = AutoModelForCausalLM
    if _resolved_mt == "mamba2" and "fla-hub" not in str(model_id).lower():
        try:
            from transformers.models.mamba2 import Mamba2ForCausalLM as _HFMamba2ForCausalLM

            _loader_cls = _HFMamba2ForCausalLM
        except Exception:
            _loader_cls = AutoModelForCausalLM
    model = load_with_native_preferred(_loader_cls.from_pretrained, load_source, **kw).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if verify_flash_attn:
        probe_cuda_flash_attn(model, dev)
    return model, tok


def load_causal_lm_safe(
    model_id: str,
    *,
    device: Any = None,
    dtype: Any = None,
    attn_implementation: str | None = None,
    install_triton_kernels: bool = True,
    verify_flash_attn: bool = False,
    freeze: bool = True,
    resolve_path_fn: Callable[[str], str] | None = None,
    tokenizer_kwargs: dict[str, Any] | None = None,
    **model_kwargs: Any,
) -> tuple[Any, Any]:
    """Load CausalLM + tokenizer safely: `USE_HUB_KERNELS=0`, dynamic FLA registration, native-preferred & Triton kernels."""
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    torch = _import_torch()
    if torch is None:
        raise RuntimeError("torch is required for load_causal_lm_safe")
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    load_source = str(model_id)
    if not os.path.isdir(load_source) and _REPO_ID_RE.match(load_source):
        if resolve_path_fn is not None:
            load_source = resolve_path_fn(load_source)
        else:
            from velarun.models import resolve_model_path

            load_source = resolve_model_path(load_source)

    # Dynamically register FLA architectures (43+ models) before AutoConfig/AutoModel instantiation,
    # while keeping HF-native `mamba2` models on `transformers.Mamba2ForCausalLM` (avoids FLA BF16/FP32 norm crash).
    _resolved_mt = ""
    try:
        from velarun.preflight.model import load_raw_config_json, register_fla_if_needed

        _, raw_cfg = load_raw_config_json(load_source, local_files_only=os.path.isdir(load_source))
        mt = str(raw_cfg.get("model_type") or "")
        _resolved_mt = mt.lower()
        if mt and _resolved_mt != "mamba2":
            register_fla_if_needed(mt)
        text_cfg = raw_cfg.get("text_config")
        if isinstance(text_cfg, dict) and text_cfg.get("model_type"):
            tmt = str(text_cfg["model_type"])
            if tmt.lower() != "mamba2":
                register_fla_if_needed(tmt)
    except Exception:
        pass

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if dev.type == "cuda":
        from velarun.worker.batch_client import verify_scheduler_handshake

        verify_scheduler_handshake(require_eval_ctrl=False, device=dev, context="load_causal_lm_safe")
        if os.name == "nt":
            enforce_wddm_vram_guard(dev)

    if install_triton_kernels and dev.type == "cuda":
        try:
            from celeris.triton_conv1d import (  # type: ignore[import-not-found]
                install_triton_causal_conv1d,
                install_triton_mamba2_ssm,
            )

            install_triton_causal_conv1d(device=dev)
            install_triton_mamba2_ssm(device=dev)
        except Exception:
            pass

    tok_kw = dict(tokenizer_kwargs or {})
    tok = load_with_native_preferred(AutoTokenizer.from_pretrained, load_source, **tok_kw)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    kw = dict(model_kwargs)
    if attn_implementation is not None:
        kw.setdefault("attn_implementation", attn_implementation)
    if dtype is not None:
        kw.setdefault("torch_dtype", dtype)
    elif "torch_dtype" not in kw and "dtype" not in kw:
        kw["torch_dtype"] = (
            torch.bfloat16
            if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if dev.type == "cuda" else torch.float32)
        )

    _loader_cls: Any = AutoModelForCausalLM
    if _resolved_mt == "mamba2" and "fla-hub" not in str(model_id).lower():
        try:
            from transformers.models.mamba2 import Mamba2ForCausalLM as _HFMamba2ForCausalLM

            _loader_cls = _HFMamba2ForCausalLM
        except Exception:
            _loader_cls = AutoModelForCausalLM
    model = load_with_native_preferred(_loader_cls.from_pretrained, load_source, **kw)
    if "device_map" not in kw:
        model = model.to(dev)
    model.eval()
    if freeze:
        for p in model.parameters():
            p.requires_grad_(False)
    if install_triton_kernels and dev.type == "cuda":
        try:
            from celeris.triton_conv1d import (  # type: ignore[import-not-found]
                install_triton_causal_conv1d,
                install_triton_mamba2_ssm,
            )

            install_triton_causal_conv1d(model, device=dev)
            install_triton_mamba2_ssm(model, device=dev)
        except Exception:
            pass
    if verify_flash_attn:
        probe_cuda_flash_attn(model, dev)
    return model, tok


def left_pad_token_ids(
    tok: Any,
    encoded: Sequence[Sequence[int]],
    device: Any,
    *,
    pad_to_multiple: int = 1,
    pad_only_if_ragged: bool = False,
) -> tuple[Any, Any, Any]:
    """Left-pad pre-tokenized sequences onto `device` via a single stacked H2D transfer."""
    torch = _import_torch()
    if torch is None:
        raise RuntimeError("torch is required for left_pad_token_ids")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    max_len = max((len(x) for x in encoded), default=0)
    if pad_to_multiple > 1 and max_len > 0:
        is_ragged = any(len(x) != max_len for x in encoded)
        if (not pad_only_if_ragged) or is_ragged:
            max_len = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
    b = len(encoded)
    ids_cpu = torch.full((b, max_len), int(pad_id), dtype=torch.long)
    mask_cpu = torch.zeros((b, max_len), dtype=torch.long)
    for i, seq in enumerate(encoded):
        seq_len = len(seq)
        if seq_len > 0:
            ids_cpu[i, max_len - seq_len :] = torch.tensor(seq, dtype=torch.long)
            mask_cpu[i, max_len - seq_len :] = 1
    pos_cpu = (mask_cpu.cumsum(dim=1) - 1).clamp(min=0)
    dev = torch.device(device)
    if dev.type == "cpu":
        return ids_cpu, mask_cpu, pos_cpu
    packed = torch.stack((ids_cpu, mask_cpu, pos_cpu), dim=0).to(dev)
    return packed[0], packed[1], packed[2]


def left_pad_encode(
    tok: Any,
    texts: Sequence[str],
    device: Any,
    *,
    pad_to_multiple: int = 1,
    pad_only_if_ragged: bool = False,
) -> tuple[Any, Any, Any]:
    """Tokenize and left-pad `texts` onto `device`."""
    encoded = [tok.encode(t, add_special_tokens=False) for t in texts]
    return left_pad_token_ids(
        tok,
        encoded,
        device,
        pad_to_multiple=pad_to_multiple,
        pad_only_if_ragged=pad_only_if_ragged,
    )


def sync_ms(ev_start: Any, ev_end: Any, t_wall0: float) -> float:
    """Measure elapsed ms via CUDA events when available, else wall-clock `perf_counter`."""
    torch = _import_torch()
    if ev_start is not None and ev_end is not None and torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        return float(ev_start.elapsed_time(ev_end))
    return (time.perf_counter() - float(t_wall0)) * 1000.0


def clear_cuda(
    device: Any = None,
    *,
    reset_peak: bool = False,
    on_clear: Callable[[], None] | None = None,
    release_workspaces: bool = False,
    trim_host: bool | None = None,
) -> None:
    """Run optional cache-clear callback, Python GC, `torch.cuda.empty_cache()`, and Linux heap trim.

    When `release_workspaces=True`, performs a deterministic zero-leak teardown across
    model switches: double `gc.collect()`, Linux `malloc_trim(0)`, `torch.cuda.synchronize()`,
    cuBLAS workspace release (`_cuda_clearCublasWorkspaces`), cuFFT plan cache clear,
    `empty_cache()`, and `ipc_collect()`.
    """
    if on_clear is not None:
        try:
            on_clear()
        except Exception:
            pass
    gc.collect()
    if release_workspaces:
        gc.collect()
    should_trim = bool(release_workspaces) if trim_host is None else bool(trim_host)
    if should_trim:
        trim_host_heap()
    torch = _import_torch()
    if torch is not None and torch.cuda.is_available():
        if release_workspaces:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            clear_cublas = getattr(getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None)
            if callable(clear_cublas):
                try:
                    clear_cublas()
                except Exception:
                    pass
            cufft_cache = getattr(
                getattr(getattr(torch, "backends", None), "cuda", None),
                "cufft_plan_cache",
                None,
            )
            cufft_clear = getattr(cufft_cache, "clear", None)
            if callable(cufft_clear):
                try:
                    cufft_clear()
                except Exception:
                    pass
        torch.cuda.empty_cache()
        if release_workspaces:
            ipc_collect = getattr(torch.cuda, "ipc_collect", None)
            if callable(ipc_collect):
                try:
                    ipc_collect()
                except Exception:
                    pass
        if reset_peak and device is not None and getattr(device, "type", "") == "cuda":
            torch.cuda.reset_peak_memory_stats(device)


def peak_gb(device: Any) -> float:
    """Return peak CUDA allocated memory in GiB (0.0 on CPU)."""
    torch = _import_torch()
    if torch is not None and getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / float(1024**3), 2)
    return 0.0


def collect_eos_ids(model: Any, tok: Any) -> set[int]:
    """Gather all stop token IDs (`eos_token_id`, `<|im_end|>`, `<|eot_id|>`, `<|endoftext|>`)."""
    out: set[int] = set()
    for src in (
        getattr(tok, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(src, int):
            out.add(int(src))
        elif isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int):
                    out.add(int(x))
    for tok_str in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        try:
            tid = tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
                out.add(int(tid))
        except Exception:
            pass
    return out


def strip_think_block(raw: str) -> str:
    """Remove `<think>...</think>` reasoning blocks from model outputs."""
    return _THINK_BLOCK_RE.sub("", str(raw or "")).strip()


def parse_batch_size_arg(raw: str | int) -> int:
    """Parse `--batch-size`: accepts a positive integer or `'auto'` / `'0'`."""
    s = str(raw).strip().lower()
    if s in ("auto", "0"):
        return 0
    try:
        val = int(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected positive int or 'auto', got {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"Expected positive int or 'auto', got {raw!r}")
    return val


def resolve_auto_batch_size(
    model: Any,
    *,
    seq_len: int,
    max_new_tokens: int = 64,
    arm_rates: Sequence[float] = (1.0,),
    recent_win: int = 32,
    device: Any = None,
    max_bs: int = 64,
    fallback_cpu: int = 4,
    vram_util: float = 0.75,
    safety: float = 1.40,
    tag: str = "[auto-bs]",
) -> int:
    """Compute a power-of-2 batch size analytically from `model.config` KV geometry and live free VRAM."""
    torch = _import_torch()
    if (
        torch is None
        or device is None
        or getattr(device, "type", str(device)) != "cuda"
        or not torch.cuda.is_available()
    ):
        return max(1, min(int(max_bs), int(fallback_cpu)))
    cfg = getattr(model, "config", None)
    n_layers = int(getattr(cfg, "num_hidden_layers", 32) or 32)
    n_q = int(getattr(cfg, "num_attention_heads", 32) or 32)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q) or n_q)
    qk_nope = int(getattr(cfg, "qk_nope_head_dim", 0) or 0)
    qk_rope = int(getattr(cfg, "qk_rope_head_dim", 0) or 0)
    v_hdim = int(getattr(cfg, "v_head_dim", 0) or 0)
    if qk_nope > 0 and v_hdim > 0:
        kv_dim_sum = (qk_nope + qk_rope) + v_hdim
        eff_kv_heads = n_q
    else:
        head_dim = int(
            getattr(cfg, "head_dim", 0)
            or (int(getattr(cfg, "hidden_size", 4096) or 4096) // max(1, n_q))
        )
        kv_dim_sum = 2 * head_dim
        eff_kv_heads = n_kv
    dtype_bytes = 2
    try:
        dtype_bytes = int(next(model.parameters()).element_size())
    except StopIteration:
        pass
    bytes_per_tok = n_layers * eff_kv_heads * kv_dim_sum * dtype_bytes
    rates = [max(1.0, float(r)) for r in (arm_rates or (1.0,))]
    eff_toks_per_item = sum(
        (float(seq_len) + float(max_new_tokens)) / r + float(recent_win)
        for r in rates
    )
    kv_gb_per_item = (bytes_per_tok * eff_toks_per_item) / float(1024**3)
    try:
        free_b, _ = torch.cuda.mem_get_info(device)
        free_gb = max(0.5, float(free_b) / float(1024**3))
    except Exception:
        return max(1, min(int(max_bs), int(fallback_cpu)))
    raw_bs = int((free_gb * float(vram_util)) // max(0.05, kv_gb_per_item * float(safety)))
    chosen = 1 if raw_bs <= 1 else (1 << (min(int(max_bs), raw_bs).bit_length() - 1))
    print(
        f"{tag} free_vram={free_gb:.1f}GB kv_per_item={kv_gb_per_item:.2f}GB "
        f"(L={n_layers} kv_h={eff_kv_heads} n_arms={len(rates)} seq={seq_len}+{max_new_tokens}) -> B={chosen}",
        flush=True,
    )
    return int(chosen)
