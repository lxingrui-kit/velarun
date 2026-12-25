#!/usr/bin/env python3
"""Ephemeral same-container warm state (in `/tmp`, zero git/repo pollution).

Tracks verified bootstrap stamps, live VRAM/perf/eval-batch measurements, and OOM ceilings
across restarts within the SAME live cloud container, while automatically invalidating if:
  - container/host boot_id or pod/instance ID changes,
  - GPU hardware signature changes,
  - namespace or session/round scope changes,
  - state file expires past TTL (default 24h) or schema changes.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import json
import os
import shlex
import sys
import tempfile
import threading
import time
from typing import Any

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]

from velarun.host.detector import vast_instance_id

SCHEMA = 1
DEFAULT_TTL_S = 24 * 3600
_THREAD_LOCK = threading.RLock()
_PLACEHOLDER_GPUS = frozenset({"", "unknown", "none", "cpu", "n/a", "gpu"})


def norm_gpu_name(name: str | None) -> str:
    """Normalize GPU signature, returning '' for placeholder values."""
    s = " ".join(str(name or "").strip().split())
    return "" if s.lower() in _PLACEHOLDER_GPUS else s


def enabled() -> bool:
    raw = (os.environ.get("VR_WARM_STATE") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def state_path(path: str | None = None) -> str:
    if path:
        return os.path.abspath(path)
    env_p = (
        os.environ.get("VR_WARM_STATE_FILE", "").strip()
        or os.environ.get("VR_WARM_STATE_PATH", "").strip()
    )
    if env_p:
        return os.path.abspath(env_p)
    return os.path.join(tempfile.gettempdir(), "velarun_warm_state.json")


def _boot_id() -> str:
    for p in ("/proc/sys/kernel/random/boot_id", "/etc/machine-id"):
        try:
            with open(p, encoding="utf-8") as fh:
                val = fh.read().strip()
            if val:
                return val
        except OSError:
            continue
    return "local"


def _pod_id() -> str:
    return (
        os.environ.get("RUNPOD_POD_ID", "").strip()
        or vast_instance_id()
        or os.environ.get("COLAB_RELEASE_TAG", "").strip()
        or os.environ.get("HOSTNAME", "").strip()
        or "host"
    )


def current_env_context(
    *,
    gpu_sig: str = "",
    namespace: str = "",
    round_name: str = "",
) -> dict[str, str]:
    ns = namespace or os.environ.get("VR_NAMESPACE", "").strip() or "default"
    rnd = round_name or os.environ.get("VR_ROUND", "").strip() or ""
    return {
        "boot_id": _boot_id(),
        "pod_id": _pod_id(),
        "gpu_sig": norm_gpu_name(gpu_sig),
        "namespace": ns,
        "round": rnd,
    }


def _new_state(ctx: dict[str, str]) -> dict[str, Any]:
    now = time.time()
    return {
        "schema": SCHEMA,
        "created_ts": now,
        "updated_ts": now,
        "updated_iso": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "context": dict(ctx),
        "base_run_id": "",
        "bootstrap": {},
        "preflight_ok": [],
        "resolved_models": {},
        "steps": {},
        "vram_peaks": {},
        "eval_bs_safe": {},
        "max_active_tokens": {},
        "oom_caps": {},
        "oom_context": {},
        "profiles": {},
        "meta": {},
    }


@contextlib.contextmanager
def _state_lock(path: str):
    lock_path = path + ".lock"
    d = os.path.dirname(lock_path)
    if d:
        os.makedirs(d, exist_ok=True)
    with _THREAD_LOCK:
        fd = None
        try:
            fd = open(lock_path, "a+", encoding="utf-8")
            if _fcntl is not None:
                _fcntl.flock(fd.fileno(), _fcntl.LOCK_EX)
            yield
        finally:
            if fd is not None:
                try:
                    if _fcntl is not None:
                        _fcntl.flock(fd.fileno(), _fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    fd.close()
                except OSError:
                    pass


def _is_compatible(doc: dict[str, Any], ctx: dict[str, str], ttl_s: float) -> tuple[bool, str]:
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return False, "schema mismatch"
    updated = float(doc.get("updated_ts") or 0.0)
    if updated <= 0 or (time.time() - updated) > float(ttl_s):
        return False, "expired"
    old = doc.get("context") or {}
    if old.get("boot_id") != ctx.get("boot_id"):
        return False, "boot_id changed"
    if old.get("pod_id") != ctx.get("pod_id"):
        return False, "pod_id changed"
    old_gpu = norm_gpu_name(old.get("gpu_sig"))
    cur_gpu = norm_gpu_name(ctx.get("gpu_sig"))
    if cur_gpu and old_gpu and old_gpu != cur_gpu:
        return False, "gpu_sig changed"
    if ctx.get("namespace") and old.get("namespace") and old.get("namespace") != ctx.get("namespace"):
        return False, "namespace changed"
    if ctx.get("round") and old.get("round") and old.get("round") != ctx.get("round"):
        return False, "round changed"
    return True, ""


def _write_atomic(path: str, doc: dict[str, Any]) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def load_warm_state(
    *,
    path: str | None = None,
    gpu_sig: str = "",
    namespace: str = "",
    round_name: str = "",
    ttl_s: float = DEFAULT_TTL_S,
) -> dict[str, Any]:
    """Load validated warm state for the current container context, clearing stale files quietly to stderr."""
    ctx = current_env_context(gpu_sig=gpu_sig, namespace=namespace, round_name=round_name)
    if not enabled():
        return _new_state(ctx)
    p = state_path(path)
    if not os.path.isfile(p):
        return _new_state(ctx)
    try:
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return _new_state(ctx)
    ok, reason = _is_compatible(doc, ctx, ttl_s)
    if not ok:
        print(f"[warm-state] clearing stale state ({reason}): {p}", file=sys.stderr, flush=True)
        try:
            os.remove(p)
        except OSError:
            pass
        return _new_state(ctx)
    # Backfill newly provided context fields (e.g. gpu_sig discovered after bootstrap)
    old_ctx = doc.setdefault("context", {})
    for k, v in ctx.items():
        if v and not old_ctx.get(k):
            old_ctx[k] = v
    return doc


def update_warm_state(
    updater,
    *,
    path: str | None = None,
    gpu_sig: str = "",
    namespace: str = "",
    round_name: str = "",
    ttl_s: float = DEFAULT_TTL_S,
) -> dict[str, Any]:
    """Atomically read-modify-write warm state under an inter-process flock."""
    ctx = current_env_context(gpu_sig=gpu_sig, namespace=namespace, round_name=round_name)
    if not enabled():
        doc = _new_state(ctx)
        updater(doc)
        return doc
    p = state_path(path)
    with _state_lock(p):
        doc = load_warm_state(
            path=p,
            gpu_sig=gpu_sig,
            namespace=namespace,
            round_name=round_name,
            ttl_s=ttl_s,
        )
        updater(doc)
        doc["updated_ts"] = time.time()
        doc["updated_iso"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _write_atomic(p, doc)
        return doc


def clear_warm_state(path: str | None = None) -> bool:
    p = state_path(path)
    removed = False
    for target in (p, p + ".lock"):
        try:
            if os.path.exists(target):
                os.remove(target)
                removed = True
        except OSError:
            pass
    return removed


def is_bootstrap_warm(
    *,
    key: str = "default",
    fingerprint: str = "",
    path: str | None = None,
    ttl_s: float = DEFAULT_TTL_S,
) -> bool:
    """Return True if bootstrap for `key` (and matching `fingerprint`) already succeeded on this live host."""
    if not enabled():
        return False
    doc = load_warm_state(path=path, ttl_s=ttl_s)
    boot = (doc.get("bootstrap") or {}).get(key)
    if not isinstance(boot, dict) or not boot.get("ok"):
        return False
    if fingerprint and str(boot.get("fingerprint") or "") != str(fingerprint):
        return False
    return True


def mark_bootstrap_warm(
    *,
    key: str = "default",
    fingerprint: str = "",
    path: str | None = None,
    gpu_sig: str = "",
) -> dict[str, Any]:
    """Record a verified bootstrap pass for this container."""
    def _upd(doc: dict[str, Any]) -> None:
        doc.setdefault("bootstrap", {})[key] = {
            "ok": True,
            "fingerprint": str(fingerprint or ""),
            "ts": time.time(),
        }
    return update_warm_state(_upd, path=path, gpu_sig=gpu_sig)


def record_vram_peak(
    profile_key: str,
    peak_gb: float,
    *,
    path: str | None = None,
    gpu_sig: str = "",
    namespace: str = "",
) -> None:
    if peak_gb <= 0:
        return

    def _upd(doc: dict[str, Any]) -> None:
        peaks = doc.setdefault("vram_peaks", {})
        peaks[str(profile_key)] = round(max(float(peaks.get(str(profile_key)) or 0.0), float(peak_gb)), 2)

    update_warm_state(_upd, path=path, gpu_sig=gpu_sig, namespace=namespace)


def record_eval_bs_state(
    profile_key: str,
    *,
    safe_bs: int | None = None,
    oom_cap_bs: int | None = None,
    oom_context: dict[str, Any] | None = None,
    max_active_tokens: int | None = None,
    path: str | None = None,
    gpu_sig: str = "",
    namespace: str = "",
) -> None:
    def _upd(doc: dict[str, Any]) -> None:
        if safe_bs is not None and int(safe_bs) > 0:
            sb = doc.setdefault("eval_bs_safe", {})
            sb[str(profile_key)] = max(int(sb.get(str(profile_key)) or 0), int(safe_bs))
        if oom_cap_bs is not None and int(oom_cap_bs) > 0:
            oc = doc.setdefault("oom_caps", {})
            prev = int(oc.get(str(profile_key)) or 0)
            oc[str(profile_key)] = min(prev, int(oom_cap_bs)) if prev > 0 else int(oom_cap_bs)
        if max_active_tokens is not None and int(max_active_tokens) > 0:
            mt = doc.setdefault("max_active_tokens", {})
            mt[str(profile_key)] = int(max_active_tokens)
        if oom_context is not None and isinstance(oom_context, dict):
            doc.setdefault("oom_context", {})[str(profile_key)] = dict(oom_context)

    update_warm_state(_upd, path=path, gpu_sig=gpu_sig, namespace=namespace)


def record_resolved_model(
    repo_id: str,
    local_path: str,
    *,
    path: str | None = None,
    gpu_sig: str = "",
    namespace: str = "",
) -> None:
    if not repo_id or not local_path:
        return

    def _upd(doc: dict[str, Any]) -> None:
        doc.setdefault("resolved_models", {})[str(repo_id)] = str(local_path)

    update_warm_state(_upd, path=path, gpu_sig=gpu_sig, namespace=namespace)


def record_profiles(
    profiles: dict[str, Any],
    *,
    path: str | None = None,
    gpu_sig: str = "",
    namespace: str = "",
) -> None:
    def _upd(doc: dict[str, Any]) -> None:
        prof = doc.setdefault("profiles", {})
        for k, v in (profiles or {}).items():
            if v is not None:
                prof[str(k)] = v

    update_warm_state(_upd, path=path, gpu_sig=gpu_sig, namespace=namespace)


def probe_shell_exports(
    *,
    key: str = "default",
    fingerprint: str = "",
    path: str | None = None,
    namespace: str = "",
    round_name: str = "",
    prefix: str = "VR_",
) -> str:
    """Return shell `export ...` lines reflecting valid warm state for launcher scripts."""
    doc = load_warm_state(path=path, namespace=namespace, round_name=round_name)
    boot = (doc.get("bootstrap") or {}).get(key)
    warm = bool(
        isinstance(boot, dict)
        and boot.get("ok")
        and (not fingerprint or str(boot.get("fingerprint") or "") == str(fingerprint))
    )
    base_rid = str(doc.get("base_run_id") or "")
    lines = [
        f"export {prefix}WARM_BOOTSTRAP={'1' if warm else '0'}",
        f"export {prefix}WARM_BASE_RUN_ID={shlex.quote(base_rid)}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args_raw = list(sys.argv[1:] if argv is None else argv)
    if args_raw and args_raw[0] in ("probe", "mark-bootstrap", "clear"):
        sub = args_raw[0]
        ap = argparse.ArgumentParser(prog=f"vr-warm-state {sub}")
        ap.add_argument("--path", default=None)
        ap.add_argument("--key", default="default")
        ap.add_argument("--fingerprint", default="")
        ap.add_argument("--namespace", "--arch", dest="namespace", default="")
        ap.add_argument("--round", dest="round_name", default="")
        ap.add_argument("--run-id", dest="run_id", default="")
        ap.add_argument("--gpu-sig", default="")
        ap.add_argument("--prefix", default="VR_")
        ns = ap.parse_args(args_raw[1:])
        if sub == "clear":
            clear_warm_state(ns.path)
            return 0
        if sub == "mark-bootstrap":
            def _upd(doc: dict[str, Any]) -> None:
                doc.setdefault("bootstrap", {})[ns.key] = {
                    "ok": True,
                    "fingerprint": str(ns.fingerprint or ""),
                    "ts": time.time(),
                }
                if ns.run_id and not doc.get("base_run_id"):
                    doc["base_run_id"] = str(ns.run_id)
            update_warm_state(
                _upd, path=ns.path, gpu_sig=ns.gpu_sig, namespace=ns.namespace, round_name=ns.round_name
            )
            return 0
        print(
            probe_shell_exports(
                key=ns.key,
                fingerprint=ns.fingerprint,
                path=ns.path,
                namespace=ns.namespace,
                round_name=ns.round_name,
                prefix=ns.prefix,
            )
        )
        return 0

    ap = argparse.ArgumentParser(description="Inspect or manage ephemeral container warm state.")
    ap.add_argument("--path", default=None, help="Override warm-state JSON path")
    ap.add_argument("--key", default="default", help="Bootstrap scope key")
    ap.add_argument("--fingerprint", default="", help="Optional requirements/env fingerprint")
    ap.add_argument("--gpu-sig", default="", help="Optional GPU signature")
    ap.add_argument("--print-boot-flag", action="store_true", help="Print '1' if bootstrap is warm else '0'")
    ap.add_argument("--mark-boot", action="store_true", help="Mark bootstrap as warm for this container")
    ap.add_argument("--clear", action="store_true", help="Remove warm-state file")
    ap.add_argument("--show", action="store_true", help="Print current warm-state JSON")
    args = ap.parse_args(args_raw)

    if args.clear:
        clear_warm_state(args.path)
        return 0
    if args.mark_boot:
        mark_bootstrap_warm(key=args.key, fingerprint=args.fingerprint, path=args.path, gpu_sig=args.gpu_sig)
        return 0
    if args.print_boot_flag:
        warm = is_bootstrap_warm(key=args.key, fingerprint=args.fingerprint, path=args.path)
        print("1" if warm else "0", flush=True)
        return 0
    doc = load_warm_state(path=args.path, gpu_sig=args.gpu_sig)
    print(json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
