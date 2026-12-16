"""Runtime platform & host environment detection (Local / Colab / RunPod / Vast.ai / Linux)."""
from __future__ import annotations

import os
import shutil

IS_LOCAL: bool = os.name == "nt"


def is_local() -> bool:
    """Return True if running on a local Windows workstation or VR_RUN_LOCAL=1."""
    flag = os.environ.get("VR_RUN_LOCAL", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if flag in ("0", "false", "no", "off"):
        return False
    return os.name == "nt"


def is_colab() -> bool:
    """Return True if running inside a Google Colab runtime."""
    plat = (os.environ.get("VR_PLATFORM") or "").strip().lower()
    if plat == "colab":
        return True
    if plat in ("runpod", "vast", "vastai"):
        return False
    return bool(os.environ.get("COLAB_RELEASE_TAG")) or os.path.exists("/var/colab")


def vast_instance_id() -> str:
    """Return Vast.ai instance ID from standard Vast container env vars, or ''."""
    raw = (
        os.environ.get("VR_VAST_INSTANCE_ID", "").strip()
        or os.environ.get("VAST_INSTANCE_ID", "").strip()
        or os.environ.get("CONTAINER_ID", "").strip()
        or os.environ.get("VAST_CONTAINERLABEL", "").strip()
    )
    if raw.upper().startswith("C."):
        raw = raw[2:].strip()
    return raw


def is_vast() -> bool:
    """Return True if running inside a Vast.ai GPU container."""
    plat = (os.environ.get("VR_PLATFORM") or "").strip().lower()
    if plat in ("vast", "vastai"):
        return True
    if plat in ("colab", "runpod"):
        return False
    if is_colab():
        return False
    return bool(
        os.environ.get("VAST_CONTAINERLABEL")
        or os.environ.get("VAST_INSTANCE_ID")
        or os.environ.get("VAST_TCP_PORT_22")
        or os.environ.get("VAST_API_KEY")
        or (os.environ.get("CONTAINER_ID") and (
            os.path.exists("/etc/vast_api_key") or os.environ.get("CONTAINER_API_KEY")
        ))
    )


IS_COLAB: bool = is_colab()
IS_VAST: bool = is_vast()


def platform_name() -> str:
    """Return normalized platform identifier: 'colab', 'vast', 'runpod', 'local', or 'linux'."""
    plat = (os.environ.get("VR_PLATFORM") or "").strip().lower()
    if plat:
        return plat
    if is_colab():
        return "colab"
    if is_vast():
        return "vast"
    if os.environ.get("RUNPOD_POD_ID"):
        return "runpod"
    if is_local():
        return "local"
    return "linux"


def refuse_local(what: str, allow: bool = False, hint: str = "", *, allow_gpu: bool = False) -> None:
    """Refuse heavy execution on local workstation unless explicitly overridden."""
    if IS_LOCAL and not (allow or allow_gpu):
        raise SystemExit(
            f"[local] Refusing to run {what} on local workstation: "
            f"real runs belong on remote GPU (Colab / RunPod / Vast.ai){hint} "
            f"(pass --allow-gpu to override)"
        )


def _dir_bytes_dedup(path: str) -> int:
    """Estimate bytes already cached under `path`, deduplicating hardlinks/symlinks by inode."""
    total = 0
    seen_inodes: set[tuple[int, int]] = set()
    try:
        for dirpath, _dirnames, filenames in os.walk(path):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    st = os.lstat(fp)
                except OSError:
                    continue
                if os.path.islink(fp):
                    continue
                ino_key = (int(st.st_dev), int(st.st_ino))
                if ino_key in seen_inodes:
                    continue
                seen_inodes.add(ino_key)
                total += int(st.st_size)
    except OSError:
        return 0
    return total


def pick_hf_home(min_gb: float | None = None, *, strict: bool = False) -> str | None:
    """Select an HF_HOME location on a large-capacity mount if not already set.

    Accounts for bytes already cached inside candidate directories (`free + cached`)
    so warm caches are not abandoned when free space dips slightly below `min_gb`.
    When `strict=True`, raises `SystemExit` if no mount meets `min_gb`.
    """
    existing = os.environ.get("HF_HOME")
    if existing:
        return existing
    default = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    cands: list[str] = []
    if os.path.isdir("/content"):
        cands.append("/content/.cache/huggingface")
    if os.path.isdir("/workspace"):
        cands.extend(("/workspace/.cache/huggingface", "/workspace/hf-cache"))
    if os.path.isdir("/data"):
        cands.append("/data/.cache/huggingface")
    cands.append(default)

    scored: list[tuple[int, int, str]] = []
    seen_real: set[str] = set()
    for c in cands:
        try:
            os.makedirs(c, exist_ok=True)
            real = os.path.realpath(c)
            if real in seen_real:
                continue
            seen_real.add(real)
            free = int(shutil.disk_usage(c).free)
            cached = _dir_bytes_dedup(c)
            scored.append((free + cached, free, c))
        except OSError:
            continue
    if not scored:
        return None
    if min_gb is None:
        raw_min = os.environ.get("VR_HF_MIN_GB")
        if raw_min:
            try:
                min_gb = float(raw_min)
            except ValueError:
                min_gb = None
    if min_gb is None:
        min_gb = 45.0 if is_colab() else 80.0
    threshold = int(min_gb * (2 ** 30))
    for effective, _free, c in sorted(scored, key=lambda x: (x[0], x[1]), reverse=True):
        if effective >= threshold:
            os.environ["HF_HOME"] = c
            return c
    if strict:
        best_eff, best_free, best_path = max(scored, key=lambda x: (x[0], x[1]))
        raise SystemExit(
            f"[hf-home] Insufficient disk space for HF_HOME: best mount {best_path} has "
            f"{best_eff / 2**30:.1f} GiB effective ({best_free / 2**30:.1f} GiB free) < {min_gb:.1f} GiB required"
        )
    best = max(scored, key=lambda x: (x[0], x[1]))[2]
    os.environ["HF_HOME"] = best
    return best
