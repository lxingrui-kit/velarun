#!/usr/bin/env python3
"""Zero-weight-download HuggingFace `config.json` & 2-layer meta-device preflight verifier (`vr-preflight`).

Catches broken HuggingFace `auto_map` / remote modeling code (e.g. removed symbols in
newer `transformers` versions), unsupported native architectures, and custom model-wrapping
mismatches in seconds without downloading multi-GB model weights.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import importlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any, Callable

PostInitCheck = Callable[[Any], tuple[bool, str]]

_REMOTE_CODE_REQUIRED_MARKERS = (
    "trust_remote_code",
    "does not recognize this architecture",
    "unrecognized model",
    "custom code",
)


@dataclass
class ModelPreflightResult:
    model: str
    resolved_source: str = ""
    ok: bool = False
    trust_remote_code: bool = True
    transformers_version: str = ""
    model_type: str = ""
    modality: str = "llm"
    architectures: list[str] = field(default_factory=list)
    has_auto_map: bool = False
    auto_map_keys: list[str] = field(default_factory=list)
    native_supported: bool = False
    loaded_class: str = ""
    hook_ok: bool | None = None
    error: str = ""
    native_fallback_ok: bool | None = None
    native_fallback_class: str = ""
    native_fallback_error: str = ""
    missing_fast_kernels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "resolved_source": self.resolved_source,
            "ok": self.ok,
            "trust_remote_code": self.trust_remote_code,
            "transformers_version": self.transformers_version,
            "model_type": self.model_type,
            "modality": self.modality,
            "architectures": list(self.architectures),
            "has_auto_map": self.has_auto_map,
            "auto_map_keys": list(self.auto_map_keys),
            "native_supported": self.native_supported,
            "loaded_class": self.loaded_class,
            "hook_ok": self.hook_ok,
            "error": self.error,
            "native_fallback_ok": self.native_fallback_ok,
            "native_fallback_class": self.native_fallback_class,
            "native_fallback_error": self.native_fallback_error,
            "missing_fast_kernels": list(self.missing_fast_kernels),
        }

    def format_line(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        src = f" -> {self.resolved_source}" if self.resolved_source and self.resolved_source != self.model else ""
        auto_s = f" auto_map={','.join(self.auto_map_keys)}" if self.has_auto_map else " auto_map=none"
        cls_s = f" class={self.loaded_class}" if self.loaded_class else ""
        hook_s = "" if self.hook_ok is None else f" hook={'ok' if self.hook_ok else 'fail'}"
        warn_s = f" WARN_MISSING_KERNELS={','.join(self.missing_fast_kernels)}" if self.missing_fast_kernels else ""
        base = (
            f"[{status}] {self.model}{src} "
            f"(type={self.model_type or '?'}, mod={self.modality}, trc={int(self.trust_remote_code)}, "
            f"native={int(self.native_supported)},{auto_s}{cls_s}{hook_s}){warn_s}"
        )
        if self.ok:
            return base
        hint = ""
        if self.native_fallback_ok is True:
            hint = f" | HINT: native trust_remote_code=False SUCCEEDS ({self.native_fallback_class})"
        elif self.native_fallback_ok is False and self.native_fallback_error:
            hint = f" | native trust_remote_code=False also failed: {self.native_fallback_error}"
        return f"{base}\n       ERROR: {self.error}{hint}"


def _hf_endpoints() -> list[str | None]:
    raw = os.environ.get("VR_HF_ENDPOINTS", "").strip()
    if raw:
        return [ep.strip() for ep in raw.split(",") if ep.strip()]
    ep = os.environ.get("HF_ENDPOINT", "").strip()
    return [ep] if ep else [None]


def load_raw_config_json(
    model_source: str,
    *,
    local_files_only: bool = False,
    endpoints: list[str | None] | None = None,
    candidate_repos: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Fetch and parse `config.json` only (zero model weight downloads), trying fallback candidates if provided."""
    src = str(model_source).strip()
    local_cfg = Path(src) / "config.json"
    if local_cfg.is_file():
        return str(Path(src)), json.loads(local_cfg.read_text(encoding="utf-8"))
    if os.path.isdir(src):
        raise FileNotFoundError(f"Local directory {src!r} does not contain config.json")

    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    cands = list(candidate_repos) if candidate_repos else [src]
    errs: list[str] = []
    eps = [None] if local_files_only else list(endpoints if endpoints is not None else _hf_endpoints())
    for repo in cands:
        for ep in eps:
            try:
                kw: dict[str, Any] = {
                    "repo_id": repo,
                    "filename": "config.json",
                    "local_files_only": local_files_only,
                }
                if ep is not None:
                    kw["endpoint"] = ep
                cfg_path = hf_hub_download(**kw)
                return repo, json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            except Exception as exc:
                ep_tag = ep or "default"
                errs.append(f"{repo}@{ep_tag}: {type(exc).__name__}: {str(exc).splitlines()[0][:140]}")
                if local_files_only:
                    break
    raise RuntimeError("Failed to fetch config.json: " + " ; ".join(errs[:4]))


_NON_FLA_KERNEL_TYPES = frozenset({
    "transformer",
    "bitnet",
    "mamba",
    "mamba2",
    "mamba3",
    "log_linear_mamba2",
    "samba",
})
_FLA_LAYER_TOKENS = ("linear", "delta", "gla", "kda", "rwkv", "hgrn", "retnet")
_FLA_MODEL_FALLBACK_TOKENS = ("qwen3_5", "qwen3_next", "delta", "gla", "kda", "rwkv", "hgrn", "retnet")
_MAMBA_MODEL_TOKENS = ("mamba", "jamba", "zamba", "bamba", "samba", "granitemoehybrid")
_MAMBA2_MODEL_TOKENS = ("mamba2", "granitemoehybrid", "bamba", "zamba2")


def _cuda_alloc_bytes() -> int:
    try:
        import sys as _sys

        torch_mod = _sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available() and torch_mod.cuda.is_initialized():
            return int(torch_mod.cuda.memory_allocated())
    except Exception:
        pass
    return 0


def _cleanup_probe_cuda_workspaces(prev_alloc: int) -> None:
    if prev_alloc != 0:
        return
    if _cuda_alloc_bytes() > 0:
        try:
            from velarun.worker.torch_guard import clear_cuda

            clear_cuda(release_workspaces=True)
        except Exception:
            pass


def _has_triton_conv1d() -> bool:
    prev_alloc = _cuda_alloc_bytes()
    try:
        from celeris.triton_conv1d import triton_causal_conv1d_available  # type: ignore[import-not-found]

        return bool(triton_causal_conv1d_available())
    except Exception:
        return False
    finally:
        _cleanup_probe_cuda_workspaces(prev_alloc)


def _has_triton_mamba2_chunk() -> bool:
    prev_alloc = _cuda_alloc_bytes()
    try:
        from celeris.triton_mamba2_chunk import triton_mamba2_chunk_scan_available  # type: ignore[import-not-found]

        return bool(triton_mamba2_chunk_scan_available())
    except Exception:
        return False
    finally:
        _cleanup_probe_cuda_workspaces(prev_alloc)


def _cfg_get_explicit_bool(raw_cfg: dict[str, Any], text_cfg: dict[str, Any], keys: tuple[str, ...]) -> bool | None:
    for k in keys:
        for src in (raw_cfg, text_cfg):
            if k in src and src[k] is not None:
                return bool(src[k])
    return None


def _cfg_has_positive_num(raw_cfg: dict[str, Any], text_cfg: dict[str, Any], keys: tuple[str, ...]) -> bool:
    for k in keys:
        for src in (raw_cfg, text_cfg):
            val = src.get(k)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                return True
    return False


def register_fla_if_needed(model_type: str) -> bool:
    """Dynamically import `fla` whenever `model_type` is not built into `transformers.CONFIG_MAPPING_NAMES`.

    Registers all 43+ FLA linear-attention / RNN architectures dynamically with zero hardcoded lists.
    Returns True if `fla` was successfully imported for this non-native `model_type`.
    """
    mt = str(model_type or "").strip()
    if not mt:
        return False
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES  # type: ignore[import-not-found]

        if mt in CONFIG_MAPPING_NAMES:
            return False
    except Exception:
        pass
    if importlib.util.find_spec("fla") is None:
        return False
    try:
        importlib.import_module("fla")
        return True
    except Exception:
        return False


def _is_fla_registered_model_type(mt: str) -> bool:
    if not mt or mt in _NON_FLA_KERNEL_TYPES:
        return False
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING  # type: ignore[import-not-found]

        extra = getattr(CONFIG_MAPPING, "_extra_content", None) or {}
        cfg_cls = extra.get(mt)
        if cfg_cls is not None and str(getattr(cfg_cls, "__module__", "")).startswith("fla."):
            return True
    except Exception:
        pass
    return False


def detect_missing_fast_kernels(raw_cfg: dict[str, Any]) -> list[str]:
    """Config-driven detection of missing CUDA/Triton fast kernel packages for hybrid/SSM/FLA architectures."""
    if not isinstance(raw_cfg, dict):
        return []
    mt = str(raw_cfg.get("model_type") or "").strip().lower()
    text_cfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else {}
    text_mt = str(text_cfg.get("model_type") or "").strip().lower()

    # Read BOTH `layer_types` AND `layers_block_type` from top-level and `text_config`
    lt: list[str] = []
    for src in (raw_cfg, text_cfg):
        for key in ("layer_types", "layers_block_type"):
            vals = src.get(key)
            if isinstance(vals, list):
                lt.extend(str(x).lower() for x in vals)

    # Dynamically register FLA architectures if non-native and `fla` is importable
    for cand_mt in (mt, text_mt):
        if cand_mt:
            register_fla_if_needed(cand_mt)

    # 1) Short causal conv1d requirement (100% config-driven)
    explicit_conv = _cfg_get_explicit_bool(raw_cfg, text_cfg, ("use_short_conv", "use_conv"))
    if explicit_conv is not None:
        needs_conv = explicit_conv
    else:
        needs_conv = _cfg_has_positive_num(
            raw_cfg,
            text_cfg,
            ("linear_conv_kernel_dim", "conv_kernel", "d_conv", "mamba_d_conv", "conv_size"),
        )

    # 2) Mamba / SSM requirement (independent check)
    needs_mamba = (
        any(("mamba" in t or "ssm" in t) for t in lt)
        or _cfg_has_positive_num(raw_cfg, text_cfg, ("mamba_n_heads", "mamba_d_state", "ssm_state_size"))
        or any(tok in mt or tok in text_mt for tok in _MAMBA_MODEL_TOKENS)
    )
    is_mamba2 = (
        any(tok in mt or tok in text_mt for tok in _MAMBA2_MODEL_TOKENS)
        or _cfg_has_positive_num(raw_cfg, text_cfg, ("mamba_n_heads", "n_groups", "mamba_n_groups"))
    )

    # 3) FLA linear-attention / delta / RWKV / GLA / KDA requirement (independent — NOT mutually exclusive!)
    needs_fla = (
        _is_fla_registered_model_type(mt)
        or _is_fla_registered_model_type(text_mt)
        or any(any(tok in t for tok in _FLA_LAYER_TOKENS) for t in lt)
        or _cfg_has_positive_num(raw_cfg, text_cfg, ("linear_num_value_heads", "linear_key_head_dim"))
        or (
            mt not in _NON_FLA_KERNEL_TYPES
            and text_mt not in _NON_FLA_KERNEL_TYPES
            and any(tok in mt or tok in text_mt for tok in _FLA_MODEL_FALLBACK_TOKENS)
        )
    )

    missing: list[str] = []
    if needs_fla and importlib.util.find_spec("fla") is None:
        missing.append("flash-linear-attention")
    if needs_mamba:
        has_mamba_fast = (importlib.util.find_spec("mamba_ssm") is not None) or (
            is_mamba2 and _has_triton_mamba2_chunk()
        )
        if not has_mamba_fast:
            missing.append("mamba-ssm")
    if needs_conv:
        has_conv_fast = (importlib.util.find_spec("causal_conv1d") is not None) or _has_triton_conv1d()
        if not has_conv_fast:
            missing.append("causal-conv1d")
    return missing


def _maybe_register_fla_model_type(model_type: str) -> None:
    """Backwards-compatible alias delegating to dynamic `register_fla_if_needed`."""
    register_fla_if_needed(model_type)


def _is_native_supported(model_type: str, architectures: list[str]) -> bool:
    from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]
    from transformers.models.auto.configuration_auto import (  # type: ignore[import-not-found]
        CONFIG_MAPPING,
        CONFIG_MAPPING_NAMES,
    )
    from transformers.models.auto.modeling_auto import (  # type: ignore[import-not-found]
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    )

    mt = str(model_type or "").strip()
    if mt in CONFIG_MAPPING_NAMES and mt in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return True
    cfg_extra = getattr(CONFIG_MAPPING, "_extra_content", None) or {}
    lm_extra = getattr(getattr(AutoModelForCausalLM, "_model_mapping", None), "_extra_content", None) or {}
    if mt and mt in cfg_extra:
        cfg_cls = cfg_extra[mt]
        if cfg_cls in lm_extra or mt in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
            return True
    known_arch = set(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values())
    for cls_or_name in lm_extra.values():
        if isinstance(cls_or_name, str):
            known_arch.add(cls_or_name)
        elif cls_or_name is not None:
            nm = getattr(cls_or_name, "__name__", "")
            if nm:
                known_arch.add(nm)
    return any(str(a) in known_arch for a in architectures)


def _slice_representative_layer_types(seq: list[Any], max_layers: int = 3) -> list[Any]:
    """Slice layer type list to `<= max_layers` while keeping >=1 representative of each unique layer type."""
    if len(seq) <= 2:
        return list(seq)
    picked: list[Any] = []
    seen: set[Any] = set()
    for item in seq:
        if item not in seen:
            seen.add(item)
            picked.append(item)
            if len(picked) >= max_layers:
                break
    if len(picked) < 2 and len(seq) >= 2:
        picked.append(seq[1])
    return picked[:max_layers]


def _shrink_single_config(sub: Any, *, max_layers: int = 3) -> None:
    if sub is None:
        return
    target_n: int | None = None
    for attr in ("layer_types", "layers_block_type"):
        seq = getattr(sub, attr, None)
        if isinstance(seq, list) and len(seq) > 2:
            sliced = _slice_representative_layer_types(seq, max_layers=max_layers)
            setattr(sub, attr, sliced)
            target_n = len(sliced) if target_n is None else max(target_n, len(sliced))

    for n_attr in ("num_hidden_layers", "num_layers", "depth"):
        n_val = getattr(sub, n_attr, None)
        if isinstance(n_val, int) and n_val > 2:
            eff_n = min(n_val, target_n if target_n is not None else 2)
            setattr(sub, n_attr, eff_n)
            if target_n is None:
                target_n = eff_n

    if target_n is None:
        n_hl = getattr(sub, "num_hidden_layers", None)
        if isinstance(n_hl, int):
            target_n = n_hl

    if isinstance(target_n, int) and target_n > 0:
        for attr in ("layer_types", "layers_block_type"):
            seq = getattr(sub, attr, None)
            if isinstance(seq, list) and len(seq) > target_n:
                setattr(sub, attr, seq[:target_n])

        fk = getattr(sub, "first_k_dense_replace", None)
        if isinstance(fk, int):
            sub.first_k_dense_replace = min(fk, max(0, target_n - 1))

        # Clamp FLA hybrid `attn["layers"]` (list or dict) to valid layer indices `< target_n`
        attn = getattr(sub, "attn", None)
        if isinstance(attn, dict) and "layers" in attn:
            raw_layers = attn.get("layers")
            if isinstance(raw_layers, list):
                valid_list = sorted({int(i) for i in raw_layers if isinstance(i, int) and 0 <= i < target_n})
                if not valid_list and raw_layers:
                    valid_list = [target_n - 1]
                attn["layers"] = valid_list
            elif isinstance(raw_layers, dict):
                valid_dict: dict[Any, Any] = {}
                first_item: tuple[Any, Any] | None = None
                for k, v in raw_layers.items():
                    if first_item is None:
                        first_item = (k, v)
                    if isinstance(k, int) and 0 <= k < target_n:
                        valid_dict[k] = v
                    elif isinstance(k, str) and k.isdigit() and 0 <= int(k) < target_n:
                        valid_dict[k] = v
                if not valid_dict and first_item is not None:
                    k0, v0 = first_item
                    clamped_k = str(target_n - 1) if isinstance(k0, str) else (target_n - 1)
                    valid_dict[clamped_k] = v0
                attn["layers"] = valid_dict

    for attr in ("n_routed_experts", "num_local_experts", "num_experts_per_tok"):
        val = getattr(sub, attr, None)
        if isinstance(val, int) and val > 2:
            setattr(sub, attr, 2)


def _meta_shrink_config(cfg: Any) -> Any:
    """Clone a HF config with <=3 representative layers (descending into text_config/vision_config)."""
    tiny = copy.deepcopy(cfg)
    _shrink_single_config(tiny, max_layers=3)
    for sub_attr in ("text_config", "vision_config"):
        sub_cfg = getattr(tiny, sub_attr, None)
        if sub_cfg is not None and sub_cfg is not tiny:
            _shrink_single_config(sub_cfg, max_layers=3)
    return tiny


def _preimport_dynamo_and_generation() -> None:
    """Eagerly import `torch._dynamo` & `GenerationMixin` outside any `meta` device context."""
    for mod_name in ("torch._dynamo", "torch.compiler", "transformers.generation"):
        try:
            importlib.import_module(mod_name)
        except ImportError:
            pass
    try:
        from transformers.generation import GenerationMixin  # noqa: F401
    except ImportError:
        pass


def load_raw_model_index_json(
    model_source: str,
    *,
    local_files_only: bool = False,
    endpoints: list[str | None] | None = None,
    candidate_repos: list[str] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any] | None] | None:
    """Fetch `model_index.json` (plus optional `transformer/config.json`) for diffusers / causal Video-DiT repos."""
    src = str(model_source).strip()
    local_idx = Path(src) / "model_index.json"
    if local_idx.is_file():
        idx_doc = json.loads(local_idx.read_text(encoding="utf-8"))
        sub_cfg: dict[str, Any] | None = None
        for sub in ("transformer", "unet", "dit"):
            p_sub = Path(src) / sub / "config.json"
            if p_sub.is_file():
                try:
                    sub_cfg = json.loads(p_sub.read_text(encoding="utf-8"))
                except Exception:
                    sub_cfg = None
                break
        return str(Path(src)), idx_doc, sub_cfg
    if os.path.isdir(src):
        return None

    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    cands = list(candidate_repos) if candidate_repos else [src]
    eps = [None] if local_files_only else list(endpoints if endpoints is not None else _hf_endpoints())
    for repo in cands:
        for ep in eps:
            try:
                kw: dict[str, Any] = {
                    "repo_id": repo,
                    "filename": "model_index.json",
                    "local_files_only": local_files_only,
                }
                if ep is not None:
                    kw["endpoint"] = ep
                idx_path = hf_hub_download(**kw)
                idx_doc = json.loads(Path(idx_path).read_text(encoding="utf-8"))
                sub_cfg = None
                for sub in ("transformer", "unet"):
                    if sub in idx_doc:
                        try:
                            kw_s = dict(kw, filename=f"{sub}/config.json")
                            sub_p = hf_hub_download(**kw_s)
                            sub_cfg = json.loads(Path(sub_p).read_text(encoding="utf-8"))
                        except Exception:
                            sub_cfg = None
                        break
                return repo, idx_doc, sub_cfg
            except Exception:
                if local_files_only:
                    break
    return None


def _detect_modality(raw: dict[str, Any], *, is_diffusers: bool = False) -> str:
    """Classify repository modality (`vlm`, `video_dit`, `diffusion`, `audio_lm`, `llm`) from config metadata."""
    if is_diffusers:
        cls_n = str(raw.get("_class_name") or "").lower()
        if "video" in cls_n or "sana" in cls_n or "wan" in cls_n or "cogvideo" in cls_n:
            return "video_dit"
        return "diffusion"
    mt = str(raw.get("model_type") or "").lower()
    archs = " ".join(str(a) for a in (raw.get("architectures") or [])).lower()
    if (
        isinstance(raw.get("vision_config"), dict)
        or "forconditionalgeneration" in archs
        or "forimagetexttotext" in archs
        or "forvision2seq" in archs
        or any(k in mt for k in ("_vl", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_5", "llava", "internvl"))
    ):
        return "vlm"
    if any(k in mt for k in ("whisper", "wav2vec", "wavlm", "hubert", "musicgen", "encodec", "speech", "audio", "mimi", "moshi")):
        return "audio_lm"
    return "llm"


def _probe_config_and_model(
    resolved_source: str,
    *,
    trust_remote_code: bool,
    local_files_only: bool,
    check_meta_init: bool,
    post_init_check: PostInitCheck | None,
    modality: str = "llm",
) -> tuple[bool, str, bool | None, str]:
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from transformers import AutoConfig, AutoModelForCausalLM  # type: ignore[import-not-found]

    try:
        cfg = AutoConfig.from_pretrained(
            resolved_source,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        if not check_meta_init:
            return True, type(cfg).__name__, None, ""

        _preimport_dynamo_and_generation()
        tiny_cfg = _meta_shrink_config(cfg)
        auto_map = getattr(tiny_cfg, "auto_map", None)

        # Pick appropriate AutoModel class for VLM (AutoModelForImageTextToText) vs CausalLM
        auto_cls = AutoModelForCausalLM
        auto_key = "AutoModelForCausalLM"
        if modality == "vlm":
            vlm_auto = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(
                transformers, "AutoModelForVision2Seq", None
            )
            if vlm_auto is not None:
                vlm_map = getattr(vlm_auto, "_model_mapping", None)
                has_remote_vlm = (
                    bool(trust_remote_code)
                    and isinstance(auto_map, dict)
                    and any(k in auto_map for k in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"))
                )
                in_native_vlm = False
                if vlm_map is not None:
                    try:
                        from transformers.models.auto import auto_factory as _auto_factory  # type: ignore[import-not-found]

                        _auto_factory._get_model_class(tiny_cfg, vlm_map)
                        in_native_vlm = True
                    except Exception:
                        in_native_vlm = False
                if has_remote_vlm or in_native_vlm:
                    auto_cls = vlm_auto
                    auto_key = vlm_auto.__name__

        has_remote_cls = (
            bool(trust_remote_code)
            and isinstance(auto_map, dict)
            and (auto_key in auto_map or "AutoModelForCausalLM" in auto_map)
        )
        if not has_remote_cls:
            from transformers.models.auto import auto_factory as _auto_factory  # type: ignore[import-not-found]

            _auto_factory._get_model_class(tiny_cfg, auto_cls._model_mapping)

        with torch.device("meta"):
            model = auto_cls.from_config(
                tiny_cfg,
                trust_remote_code=trust_remote_code,
            )
        cls_name = type(model).__name__
        if post_init_check is None:
            return True, cls_name, None, ""
        hook_ok, hook_err = post_init_check(model)
        return bool(hook_ok), cls_name, bool(hook_ok), str(hook_err or "")
    except Exception as exc:
        parts = [f"{type(exc).__name__}: {' | '.join(l.strip() for l in str(exc).strip().splitlines()[:3] if l.strip())[:360]}"]
        cause = exc.__cause__ or exc.__context__
        seen: set[int] = {id(exc)}
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            c_txt = " | ".join(l.strip() for l in str(cause).strip().splitlines()[:2] if l.strip())[:240]
            parts.append(f"caused by {type(cause).__name__}: {c_txt}")
            cause = cause.__cause__ or cause.__context__
        return False, "", (False if post_init_check is not None else None), " ; ".join(parts)


def check_model_config(
    model_source: str,
    *,
    trust_remote_code: bool = True,
    native_preferred: bool = False,
    local_files_only: bool = False,
    check_meta_init: bool = True,
    post_init_check: PostInitCheck | None = None,
    candidate_repos: list[str] | None = None,
    endpoints: list[str | None] | None = None,
) -> ModelPreflightResult:
    """Verify `config.json` + AutoConfig + 2-layer meta CausalLM (+ optional custom hook) with 0 weight downloads."""
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    try:
        import transformers  # type: ignore[import-not-found]

        tf_ver = str(getattr(transformers, "__version__", ""))
    except Exception:
        tf_ver = ""

    effective_trc = False if native_preferred else bool(trust_remote_code)
    res = ModelPreflightResult(
        model=str(model_source),
        trust_remote_code=effective_trc,
        transformers_version=tf_ver,
    )
    try:
        resolved, raw = load_raw_config_json(
            model_source,
            local_files_only=local_files_only,
            endpoints=endpoints,
            candidate_repos=candidate_repos,
        )
    except Exception as exc:
        # Fallback: diffusers / causal Video-DiT repos use `model_index.json` instead of top-level `config.json`.
        diff_info = load_raw_model_index_json(
            model_source,
            local_files_only=local_files_only,
            endpoints=endpoints,
            candidate_repos=candidate_repos,
        )
        if diff_info is not None:
            d_resolved, idx_doc, sub_cfg = diff_info
            res.resolved_source = d_resolved
            cls_n = str(idx_doc.get("_class_name") or "DiffusionPipeline")
            res.model_type = str((sub_cfg or {}).get("_class_name") or cls_n)
            res.modality = _detect_modality(idx_doc, is_diffusers=True)
            res.architectures = [cls_n]
            res.loaded_class = cls_n
            has_diffusers = importlib.util.find_spec("diffusers") is not None
            res.native_supported = has_diffusers
            if not has_diffusers:
                res.missing_fast_kernels = ["diffusers"]
                res.ok = False
                res.error = "Package `diffusers` is required for this pipeline repo (model_index.json)"
            else:
                res.ok = True
            return res
        res.error = f"{type(exc).__name__}: {str(exc)[:240]}"
        return res

    res.resolved_source = resolved
    res.model_type = str(raw.get("model_type") or "")
    res.modality = _detect_modality(raw, is_diffusers=False)
    res.architectures = [str(a) for a in (raw.get("architectures") or [])]
    res.missing_fast_kernels = detect_missing_fast_kernels(raw)
    _maybe_register_fla_model_type(res.model_type)
    auto_map = raw.get("auto_map")
    if isinstance(auto_map, dict) and auto_map:
        res.has_auto_map = True
        res.auto_map_keys = sorted(str(k) for k in auto_map.keys())
    try:
        res.native_supported = _is_native_supported(res.model_type, res.architectures)
    except Exception:
        res.native_supported = False

    ok, cls_name, hook_ok, err = _probe_config_and_model(
        resolved,
        trust_remote_code=effective_trc,
        local_files_only=local_files_only,
        check_meta_init=check_meta_init,
        post_init_check=post_init_check,
        modality=res.modality,
    )
    if (not ok) and native_preferred and res.has_auto_map:
        err_low = err.lower()
        if any(m in err_low for m in _REMOTE_CODE_REQUIRED_MARKERS) or (not res.native_supported):
            rc_ok, rc_cls, rc_hook, rc_err = _probe_config_and_model(
                resolved,
                trust_remote_code=True,
                local_files_only=local_files_only,
                check_meta_init=check_meta_init,
                post_init_check=post_init_check,
                modality=res.modality,
            )
            res.trust_remote_code = True
            ok, cls_name, hook_ok, err = rc_ok, rc_cls, rc_hook, rc_err

    res.ok = ok
    res.loaded_class = cls_name
    res.hook_ok = hook_ok
    res.error = err

    if not ok and effective_trc and res.has_auto_map:
        fb_ok, fb_cls, _fb_hook, fb_err = _probe_config_and_model(
            resolved,
            trust_remote_code=False,
            local_files_only=local_files_only,
            check_meta_init=check_meta_init,
            post_init_check=post_init_check,
            modality=res.modality,
        )
        res.native_fallback_ok = fb_ok
        res.native_fallback_class = fb_cls
        res.native_fallback_error = fb_err

    return res


def check_models(
    models: list[str],
    *,
    trust_remote_code: bool = True,
    native_preferred: bool = False,
    local_files_only: bool = False,
    check_meta_init: bool = True,
    post_init_check: PostInitCheck | None = None,
) -> list[ModelPreflightResult]:
    return [
        check_model_config(
            m,
            trust_remote_code=trust_remote_code,
            native_preferred=native_preferred,
            local_files_only=local_files_only,
            check_meta_init=check_meta_init,
            post_init_check=post_init_check,
        )
        for m in models
    ]


def _load_hook(spec: str | None) -> PostInitCheck | None:
    if not spec or not spec.strip():
        return None
    mod_name, sep, attr = spec.strip().partition(":")
    if not sep or not attr:
        raise ValueError(f"Expected 'module.path:callable', got {spec!r}")
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)


def _parse_bool_flag(raw: str) -> bool:
    v = str(raw).strip().lower()
    if v in ("1", "true", "yes", "y"):
        return True
    if v in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected true/false, got {raw!r}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-weight-download HuggingFace model config.json & meta-init preflight (vr-preflight)"
    )
    ap.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model repo ID or local dir (repeatable or comma-separated)",
    )
    ap.add_argument("--trust-remote-code", type=_parse_bool_flag, default=True)
    ap.add_argument("--native-preferred", action="store_true", help="Prefer native transformers class before remote code")
    ap.add_argument("--local-only", action="store_true", help="Only inspect local dirs / HF local cache")
    ap.add_argument("--no-meta-init", action="store_true", help="Only verify AutoConfig (skip 2-layer meta CausalLM init)")
    ap.add_argument("--check-hook", default=None, help="Optional 'module:func(model)->(ok,err)' structural check")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    models: list[str] = []
    for raw in args.model:
        for tok in str(raw).split(","):
            tok = tok.strip()
            if tok and tok not in models:
                models.append(tok)
    hook = _load_hook(args.check_hook)
    results = check_models(
        models,
        trust_remote_code=bool(args.trust_remote_code),
        native_preferred=bool(args.native_preferred),
        local_files_only=bool(args.local_only),
        check_meta_init=not bool(args.no_meta_init),
        post_init_check=hook,
    )
    if args.json:
        print(json.dumps({
            "all_ok": all(r.ok for r in results),
            "results": [r.to_dict() for r in results],
        }, ensure_ascii=False, indent=2))
    else:
        n_ok = sum(1 for r in results if r.ok)
        print(f"[vr-preflight] checked={len(results)} passed={n_ok}", flush=True)
        for r in results:
            print(f"  {r.format_line()}", flush=True)
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
