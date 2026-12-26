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
            f"(type={self.model_type or '?'}, trc={int(self.trust_remote_code)}, "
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


def detect_missing_fast_kernels(raw_cfg: dict[str, Any]) -> list[str]:
    """Detect missing CUDA/Triton kernel packages required by hybrid linear-attention / SSM architectures."""
    if not isinstance(raw_cfg, dict):
        return []
    mt = str(raw_cfg.get("model_type") or "").lower()
    text_cfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else {}
    lt_raw = raw_cfg.get("layer_types") or text_cfg.get("layer_types") or []
    lt = [str(x).lower() for x in lt_raw] if isinstance(lt_raw, list) else []

    needs_fla_no_conv = mt in (
        "rwkv7",
        "rwkv6",
        "rwkv",
        "retnet",
        "hgrn",
        "hgrn2",
    )
    needs_fla = any(t in ("linear_attention", "gated_delta", "deltanet") for t in lt) or mt in (
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_next",
        "gla",
        "delta_net",
        "gated_deltanet",
    )
    needs_mamba = any("mamba" in t or "ssm" in t for t in lt) or any(k in mt for k in ("mamba", "jamba", "zamba"))

    missing: list[str] = []
    if needs_fla_no_conv:
        if importlib.util.find_spec("fla") is None:
            missing.append("flash-linear-attention")
    elif needs_fla:
        if importlib.util.find_spec("fla") is None:
            missing.append("flash-linear-attention")
        if importlib.util.find_spec("causal_conv1d") is None:
            missing.append("causal-conv1d")
    elif needs_mamba:
        if importlib.util.find_spec("mamba_ssm") is None:
            missing.append("mamba-ssm")
        if importlib.util.find_spec("causal_conv1d") is None:
            missing.append("causal-conv1d")
    return missing


_FLA_REGISTERED_MODEL_TYPES = frozenset({
    "rwkv7",
    "rwkv6",
    "gla",
    "delta_net",
    "gated_deltanet",
    "hgrn",
    "hgrn2",
    "retnet",
    "abc",
    "gsa",
    "nsa",
    "pa",
    "forgetting_transformer",
})


def _maybe_register_fla_model_type(model_type: str) -> None:
    """Import `fla` when probing an FLA-registered architecture (`rwkv7`, `gla`, etc.) with `auto_map=None`."""
    mt = str(model_type or "").strip().lower()
    if mt in _FLA_REGISTERED_MODEL_TYPES and importlib.util.find_spec("fla") is not None:
        try:
            importlib.import_module("fla")
        except Exception:
            pass


def _is_native_supported(model_type: str, architectures: list[str]) -> bool:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES  # type: ignore[import-not-found]
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES  # type: ignore[import-not-found]

    mt = str(model_type or "").strip()
    if mt in CONFIG_MAPPING_NAMES and mt in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return True
    known_arch = set(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values())
    return any(str(a) in known_arch for a in architectures)


def _meta_shrink_config(cfg: Any) -> Any:
    """Clone a HF config with <=2 layers so `meta`-device instantiation finishes in milliseconds."""
    tiny = copy.deepcopy(cfg)
    n_layers = getattr(tiny, "num_hidden_layers", None)
    if isinstance(n_layers, int) and n_layers > 2:
        tiny.num_hidden_layers = 2
        layer_types = getattr(tiny, "layer_types", None)
        if isinstance(layer_types, list) and len(layer_types) > 2:
            tiny.layer_types = layer_types[:2]
    fk = getattr(tiny, "first_k_dense_replace", None)
    if isinstance(fk, int) and isinstance(getattr(tiny, "num_hidden_layers", None), int):
        tiny.first_k_dense_replace = min(fk, max(0, tiny.num_hidden_layers - 1))
    for attr in ("n_routed_experts", "num_local_experts", "num_experts_per_tok"):
        val = getattr(tiny, attr, None)
        if isinstance(val, int) and val > 2:
            setattr(tiny, attr, 2)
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


def _probe_config_and_model(
    resolved_source: str,
    *,
    trust_remote_code: bool,
    local_files_only: bool,
    check_meta_init: bool,
    post_init_check: PostInitCheck | None,
) -> tuple[bool, str, bool | None, str]:
    import torch  # type: ignore[import-not-found]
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
        has_remote_lm = (
            bool(trust_remote_code)
            and isinstance(auto_map, dict)
            and ("AutoModelForCausalLM" in auto_map)
        )
        if not has_remote_lm:
            from transformers.models.auto import auto_factory as _auto_factory  # type: ignore[import-not-found]

            _auto_factory._get_model_class(tiny_cfg, AutoModelForCausalLM._model_mapping)

        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(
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
        res.error = f"{type(exc).__name__}: {str(exc)[:240]}"
        return res

    res.resolved_source = resolved
    res.model_type = str(raw.get("model_type") or "")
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
