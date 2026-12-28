"""Fast HuggingFace model resolution, multi-source speed probing, trickle watchdog, and async prefetch.

Key capabilities:
- Xet (`hf_xet`) + `hf_transfer` high-speed download with automatic no-Xet fallback.
- Subprocess stall (`stall_s=45`) and sustained trickle-rate (`trickle_min_mbps=15.0` over `60s`)
  watchdog with process-group `SIGKILL` and cloud fail-fast `SlowDownloadAbort`.
- Token-aware gated-repo fallback mirror ordering and multi-endpoint Range speed probing.
- Disk-budgeted `AsyncModelPrefetcher` (overlaps next-model download with GPU compute while
  enforcing a configurable free-space reserve) and `prune_unused_hf_models`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.request

from velarun.logging import livelog, runlog

os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "15")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

REPO_ID_RE = re.compile(r"^[\w.\-]+/[\w.\-]+$")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

DEFAULT_FALLBACK_MIRRORS: dict[str, tuple[str, ...]] = {
    "meta-llama/Llama-3.1-8B-Instruct": (
        "unsloth/Llama-3.1-8B-Instruct",
        "NousResearch/Meta-Llama-3.1-8B-Instruct",
    ),
    "meta-llama/Llama-3.2-1B-Instruct": (
        "unsloth/Llama-3.2-1B-Instruct",
    ),
    "mistralai/Mistral-7B-Instruct-v0.3": (
        "unsloth/mistral-7b-instruct-v0.3",
    ),
}

DEFAULT_PREFETCH_RESERVE_GB = 10.0


from velarun._primitives import env_any as _env_any, env_float as _env_float


HF_MIN_MBPS = _env_float(("VR_HF_MIN_MBPS",), 15.0)
HF_SPEED_MB = _env_float(("VR_HF_SPEED_MB",), 8.0)
HF_STALL_S = _env_float(("VR_HF_STALL_S",), 45.0)
HF_HEARTBEAT_S = _env_float(("VR_HF_HEARTBEAT_S",), 15.0)
HF_TRICKLE_MIN_MBPS = _env_float(("VR_HF_TRICKLE_MIN_MBPS",), 15.0)
HF_MAX_WORKERS_DEFAULT = 16
IO_TIMEOUT_S = 20.0


def _resolve_hf_max_workers(max_workers: int | None = None) -> int:
    if max_workers is not None:
        return max(1, int(max_workers))
    raw = _env_any("VR_HF_MAX_WORKERS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return HF_MAX_WORKERS_DEFAULT


class SlowDownloadAbort(RuntimeError):
    """Raised when sustained HF download throughput falls below the configured MB/s floor."""


@dataclass
class DownloadConfig:
    """Parameterized configuration for HuggingFace model resolution and prefetching."""

    min_mbps: float | None = None
    speed_mb: float | None = None
    stall_s: float | None = None
    heartbeat_s: float | None = None
    trickle_min_mbps: float | None = None
    io_timeout_s: float = IO_TIMEOUT_S
    fail_fast_slow: bool | None = None
    use_mirror: bool | None = None
    use_hf_transfer: bool | None = None
    disable_xet: bool | None = None
    max_workers: int | None = None
    prefetch_reserve_gb: float | None = None
    fallback_mirrors: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: dict(DEFAULT_FALLBACK_MIRRORS)
    )
    default_model_path: str | None = None


def _brief(exc: BaseException) -> str:
    head = str(exc).strip().splitlines() or [""]
    return f"{type(exc).__name__}: {head[0][:160]}"


def is_cloud_fail_fast_slow(override: bool | None = None) -> bool:
    """Return True if sustained slow downloads should abort immediately (to stop cloud billing)."""
    if override is not None:
        return bool(override)
    raw = _env_any("VR_HF_FAIL_FAST_SLOW").lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    in_colab = False
    try:
        from velarun.host.detector import is_colab

        in_colab = bool(is_colab())
    except Exception:
        in_colab = False
    return bool(
        in_colab
        or os.environ.get("VAST_CONTAINERLABEL")
        or os.environ.get("RUNPOD_POD_ID")
        or os.environ.get("IS_VAST", "").strip() == "1"
    )


def _hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        return tok
    base = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    tp = os.path.join(base, "token")
    try:
        if os.path.isfile(tp):
            with open(tp, encoding="utf-8", errors="ignore") as fh:
                return fh.read().strip()
    except OSError:
        pass
    return ""


def _hf_auth_headers(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    hdrs: dict[str, str] = dict(extra) if extra else {}
    tok = _hf_token()
    if tok:
        hdrs.setdefault("Authorization", f"Bearer {tok}")
    return hdrs


def has_hf_token() -> bool:
    """Return True if a HuggingFace token is configured via env or local cache."""
    return bool(_hf_token())


def repo_candidates(
    model_path: str | None,
    *,
    fallback_mirrors: Mapping[str, Sequence[str]] | None = None,
    default_model_path: str = "",
) -> list[str]:
    """Return ordered list of HF repo IDs to try (preferring open mirrors when no HF token exists)."""
    p = str(model_path if model_path else default_model_path)
    if not p or os.path.isdir(p) or not REPO_ID_RE.match(p):
        return [p] if p else []
    table = DEFAULT_FALLBACK_MIRRORS if fallback_mirrors is None else fallback_mirrors
    mirrors = list(table.get(p, ()))
    first_mode = _env_any("VR_MODEL_FIRST").lower()
    if mirrors and (first_mode == "mirror" or not has_hf_token()):
        return [*mirrors, p]
    return [p, *mirrors]


def hf_endpoints(*, use_mirror: bool | None = None) -> list[str]:
    """Return deduplicated list of HF endpoints (`HF_ENDPOINT` first, then official, optional hf-mirror)."""
    out: list[str] = []
    cur = os.environ.get("HF_ENDPOINT")
    cands: list[str] = ([cur] if cur else []) + ["https://huggingface.co"]
    want_mirror = (
        bool(use_mirror)
        if use_mirror is not None
        else (_env_any("VR_HF_USE_MIRROR").lower() in ("1", "true", "yes"))
    )
    if want_mirror:
        cands.append("https://hf-mirror.com")
    for ep in cands:
        ep_s = str(ep).rstrip("/")
        if ep_s and ep_s not in out:
            out.append(ep_s)
    return out


def probe_repo(repo: str, *, endpoints: Sequence[str] | None = None) -> str:
    """Probe repo file access (`config.json`, `adapter_config.json`, `README.md`) to catch gated 403s."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    errs: list[str] = []
    probe_files = ("config.json", "adapter_config.json", "README.md")
    eps = list(endpoints) if endpoints is not None else hf_endpoints()
    for endpoint in eps:
        endpoint_err: Exception | None = None
        for fname in probe_files:
            try:
                return str(hf_hub_download(repo_id=repo, filename=fname, endpoint=endpoint))
            except Exception as exc:
                endpoint_err = exc
                err_str = _brief(exc)
                if "404" in err_str or "EntryNotFound" in err_str:
                    continue
                break
        if endpoint_err is not None:
            errs.append(f"{endpoint}: {_brief(endpoint_err)}")
    raise RuntimeError("; ".join(errs)[:400] if errs else f"{repo}: no probe file found")


def is_snapshot_complete(path: str | None) -> bool:
    """Return True if local snapshot directory has all weight shards referenced by its index."""
    if not path or not os.path.isdir(path):
        return False
    if not os.path.isfile(os.path.join(path, "config.json")):
        return any(n.endswith((".safetensors", ".bin", ".pt")) for n in os.listdir(path))
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index):
        try:
            with open(index, encoding="utf-8") as f:
                shards = set((json.load(f).get("weight_map") or {}).values())
        except Exception:
            return False
        return bool(shards) and all(os.path.isfile(os.path.join(path, s)) for s in shards)
    return any(n.endswith((".safetensors", ".bin", ".pt")) for n in os.listdir(path))


def cached_snapshot(repo: str) -> str | None:
    """Return local cached snapshot path if complete (zero network), else None."""
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    try:
        path = snapshot_download(repo_id=repo, local_files_only=True)
    except Exception:
        return None
    return str(path) if is_snapshot_complete(str(path)) else None


def _repo_weight_files(endpoint: str, repo: str, *, io_timeout_s: float = IO_TIMEOUT_S) -> list[str]:
    url = f"{endpoint}/api/models/{repo}"
    try:
        req = urllib.request.Request(url, headers=_hf_auth_headers())
        with urllib.request.urlopen(req, timeout=io_timeout_s) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        names = [str(f.get("rfilename", "")) for f in (info.get("siblings") or [])]
        return [n for n in names if n.endswith((".safetensors", ".bin", ".pt"))]
    except Exception:
        return []


def _speed_bps(
    endpoint: str,
    repo: str,
    *,
    speed_mb: float | None = None,
    io_timeout_s: float = IO_TIMEOUT_S,
) -> float:
    want = int((HF_SPEED_MB if speed_mb is None else float(speed_mb)) * 1024 * 1024)
    names = _repo_weight_files(endpoint, repo, io_timeout_s=io_timeout_s)
    if not names:
        return 0.0
    url = f"{endpoint}/{repo}/resolve/main/{names[0]}"
    req = urllib.request.Request(url, headers=_hf_auth_headers({"Range": f"bytes=0-{want - 1}"}))
    got, t0 = 0, time.time()
    with urllib.request.urlopen(req, timeout=io_timeout_s) as resp:
        while got < want:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            got += len(chunk)
    return got / max(time.time() - t0, 1e-3)


def measure_sources(
    repo: str,
    quiet: bool = False,
    *,
    endpoints: Sequence[str] | None = None,
    speed_mb: float | None = None,
    io_timeout_s: float = IO_TIMEOUT_S,
) -> list[tuple[str, float]]:
    """Measure download bandwidth (B/s) across candidate HF endpoints."""
    out: list[tuple[str, float]] = []
    eps = list(endpoints) if endpoints is not None else hf_endpoints()
    for endpoint in eps:
        try:
            bps = _speed_bps(endpoint, repo, speed_mb=speed_mb, io_timeout_s=io_timeout_s)
        except Exception as exc:
            bps = 0.0
            if not quiet:
                print(f"[model] source {endpoint} speed test failed: {_brief(exc)}", file=sys.stderr)
        if not quiet:
            print(f"[model] source {endpoint} measured {bps / 1e6:.1f} MB/s", file=sys.stderr)
        out.append((endpoint, bps))
    return out


def order_sources(
    measured: Sequence[tuple[str, float]],
    min_mbps: float | None = None,
) -> list[tuple[str, float]]:
    """Sort endpoints: qualifying sources (`>= min_mbps`) fastest-first, then slower fallbacks."""
    lim = (HF_MIN_MBPS if min_mbps is None else float(min_mbps)) * 1e6
    good = sorted((x for x in measured if x[1] >= lim), key=lambda x: -x[1])
    slow = sorted((x for x in measured if x[1] < lim), key=lambda x: -x[1])
    return good + slow


def hub_repo_dir(repo: str) -> str:
    base = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(base, "hub", "models--" + str(repo).replace("/", "--"))


def xet_cache_dir() -> str:
    explicit = os.environ.get("HF_XET_CACHE", "").strip()
    if explicit:
        return explicit
    base = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(base, "xet")


def _module_available(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def _hf_xet_high_perf_supported() -> bool:
    try:
        from huggingface_hub import constants as hf_const  # type: ignore[import-not-found]

        return hasattr(hf_const, "HF_XET_HIGH_PERFORMANCE")
    except Exception:
        return False


def build_download_env(
    endpoint: str,
    *,
    disable_xet: bool,
    use_hf_transfer: bool | None = None,
) -> tuple[dict[str, str], str]:
    """Build subprocess env preferring Xet + `hf_transfer`, with explicit Xet fallback control."""
    env = dict(os.environ, HF_ENDPOINT=endpoint)
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["TQDM_DISABLE"] = "1"
    # Prevent sitecustomize / clean-console ANSI resets from polluting captured snapshot path stdout.
    env["VR_CLEAN_CONSOLE"] = "0"
    env["VR_COLOR"] = "0"
    if disable_xet:
        env["HF_HUB_DISABLE_XET"] = "1"
    else:
        env.pop("HF_HUB_DISABLE_XET", None)

    xet_active = (not disable_xet) and _module_available("hf_xet")
    if xet_active:
        env.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        # Avoid huggingface_hub>=1.x FutureWarning from deprecated HF_HUB_ENABLE_HF_TRANSFER when Xet is active.
        env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
        proto = "xet"
        return env, proto

    # Avoid emitting deprecated HF_HUB_ENABLE_HF_TRANSFER=1 FutureWarning when modern huggingface_hub
    # already supports HF_XET_HIGH_PERFORMANCE (unless caller explicitly forced use_hf_transfer=True).
    xet_env_supported = _hf_xet_high_perf_supported()
    if use_hf_transfer is not None:
        want_transfer = bool(use_hf_transfer)
    elif xet_env_supported:
        want_transfer = False
    else:
        want_transfer = _env_any("VR_HF_TRANSFER", default="1").lower() not in (
            "0", "false", "no",
        )
        explicit_transfer = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "").strip().lower()
        if explicit_transfer in ("0", "false", "no"):
            want_transfer = False

    has_transfer = _module_available("hf_transfer")
    if want_transfer and has_transfer:
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        proto = "hf_transfer"
    else:
        if use_hf_transfer is False:
            env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        else:
            env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
        proto = "http"
    return env, proto


def _proc_io_write_bytes(pid: int) -> int | None:
    """O(1) Linux `/proc/<pid>/io` `write_bytes` probe avoiding slow `os.walk(xet_dir)`."""
    if os.name == "nt" or pid <= 0:
        return None
    try:
        with open(f"/proc/{int(pid)}/io", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if ln.startswith("write_bytes:"):
                    return int(ln.split(":", 1)[1].strip())
    except (OSError, ValueError):
        return None
    return None


def _dir_bytes(path: str) -> int:
    if not path or not os.path.isdir(path):
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def download_source(
    repo: str,
    endpoint: str,
    *,
    stall_s: float | None = None,
    quiet: bool = False,
    cancel_event: threading.Event | None = None,
    disable_xet: bool | None = None,
    heartbeat_s: float | None = None,
    trickle_min_mbps: float | None = None,
    trickle_window_s: float | None = None,
    use_hf_transfer: bool | None = None,
    max_workers: int | None = None,
) -> str:
    """Download a repo snapshot from `endpoint` in an isolated subprocess with stall & trickle watchdogs."""
    stall = HF_STALL_S if stall_s is None else float(stall_s)
    hb = HF_HEARTBEAT_S if heartbeat_s is None else float(heartbeat_s)
    eff_workers = _resolve_hf_max_workers(max_workers)
    if trickle_min_mbps is not None:
        trickle_mbps = float(trickle_min_mbps)
    else:
        raw_tm = _env_any("VR_HF_TRICKLE_MIN_MBPS")
        trickle_mbps = float(raw_tm) if raw_tm else HF_TRICKLE_MIN_MBPS
    if trickle_window_s is not None:
        trickle_win_s = max(0.0, float(trickle_window_s))
    else:
        trickle_win_s = max(stall, 60.0) if (trickle_mbps > 0 and stall >= 10.0) else 0.0
    min_win_bytes = int(trickle_mbps * 1e6 * trickle_win_s) if trickle_win_s > 0 else 0

    if disable_xet is None:
        xet_off = os.environ.get("HF_HUB_DISABLE_XET", "").strip().lower() in ("1", "true", "yes")
    else:
        xet_off = bool(disable_xet)

    code = (
        "import inspect, sys\n"
        "from huggingface_hub import snapshot_download\n"
        "kw = {'repo_id': sys.argv[1]}\n"
        "if 'max_workers' in inspect.signature(snapshot_download).parameters:\n"
        "    kw['max_workers'] = int(sys.argv[2])\n"
        "print(snapshot_download(**kw), flush=True)\n"
    )
    env, proto = build_download_env(endpoint, disable_xet=xet_off, use_hf_transfer=use_hf_transfer)
    show_progress = (not quiet) and (
        _env_any("VR_DOWNLOAD_PROGRESS", default="0").lower() in ("1", "true", "yes")
    )
    if show_progress:
        print(f"[model] downloading {repo} ({proto}, {endpoint}) ...", file=sys.stderr, flush=True)
    popen_kw: dict[str, Any] = {
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name != "nt":
        popen_kw["start_new_session"] = True
    proc = subprocess.Popen([sys.executable, "-c", code, repo, str(eff_workers)], **popen_kw)
    hub = hub_repo_dir(repo)
    xet_dir = "" if xet_off else xet_cache_dir()
    init_hub = last_hub = _dir_bytes(hub)
    init_io = _proc_io_write_bytes(getattr(proc, "pid", 0))
    use_proc_io = init_io is not None
    init_xet = last_xet = (
        int(init_io)
        if use_proc_io and init_io is not None
        else (_dir_bytes(xet_dir) if (xet_dir and os.path.isdir(xet_dir)) else 0)
    )
    t_start = moved = last_hb = win_t = time.time()
    win_bytes = init_hub + init_xet
    out = err = ""
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError(f"{endpoint} download cancelled")
            try:
                out, err = proc.communicate(timeout=5)
                break
            except subprocess.TimeoutExpired:
                pass
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError(f"{endpoint} download cancelled")
            now_t = time.time()
            now_hub = _dir_bytes(hub)
            if use_proc_io:
                io_b = _proc_io_write_bytes(getattr(proc, "pid", 0))
                now_xet = int(io_b) if io_b is not None else last_xet
            else:
                now_xet = _dir_bytes(xet_dir) if (xet_dir and os.path.isdir(xet_dir)) else 0
            if now_hub > last_hub or now_xet > last_xet:
                last_hub = max(last_hub, now_hub)
                last_xet = max(last_xet, now_xet)
                moved = now_t
            elif now_t - moved > stall:
                raise RuntimeError(
                    f"{endpoint} download stalled for {stall:.0f}s (downloaded {last_hub / 2**30:.1f}G)"
                )
            if trickle_win_s > 0:
                cur_total = now_hub + now_xet
                if cur_total - win_bytes >= min_win_bytes:
                    win_bytes = cur_total
                    win_t = now_t
                elif now_t - win_t >= trickle_win_s:
                    gain_mb = max(0, cur_total - win_bytes) / 1e6
                    rate_mbs = gain_mb / max(1e-3, now_t - win_t)
                    raise SlowDownloadAbort(
                        f"{endpoint} download too slow over {now_t - win_t:.0f}s "
                        f"({rate_mbs:.2f} MB/s < {trickle_mbps:.2f} MB/s, downloaded {last_hub / 2**30:.1f}G)"
                    )
            if show_progress and hb > 0 and (now_t - last_hb) >= hb:
                dt = max(1e-3, now_t - t_start)
                dhub = max(0, now_hub - init_hub)
                dxet = max(0, now_xet - init_xet) if xet_dir else 0
                rate_mbs = (dhub if dhub > 0 else dxet) / dt / 1e6
                xet_seg = f" | xet +{dxet / 2**30:.2f}GiB" if xet_dir else ""
                print(
                    f"[model] downloading {repo} ({proto}, {endpoint}): "
                    f"repo={now_hub / 2**30:.2f}GiB{xet_seg} | {rate_mbs:.1f} MB/s ({dt:.0f}s)",
                    file=sys.stderr,
                    flush=True,
                )
                last_hb = now_t
    finally:
        if proc.poll() is None:
            if os.name != "nt" and isinstance(getattr(proc, "pid", None), int) and proc.pid > 0:
                try:
                    import signal

                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    proc.kill()
            else:
                proc.kill()
            try:
                proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    if proc.returncode != 0:
        tail = (err or "").strip().splitlines() or ["?"]
        raise RuntimeError(f"{endpoint} download failed: {tail[-1][:200]}")
    lines = (out or "").strip().splitlines()
    return _ANSI_ESCAPE_RE.sub("", lines[-1]).strip() if lines else ""


def fetch_repo(
    repo: str,
    *,
    tries: int = 3,
    quiet: bool = False,
    cancel_event: threading.Event | None = None,
    config: DownloadConfig | None = None,
) -> str:
    """Fetch a HuggingFace repo using high-speed channels with Xet fallback and cloud fail-fast."""
    cfg = config or DownloadConfig()
    eps = hf_endpoints(use_mirror=cfg.use_mirror)
    probe_repo(repo, endpoints=eps)
    want_speedtest = _env_any("VR_HF_SPEEDTEST") == "1"
    if len(eps) > 1 or want_speedtest:
        measured = measure_sources(
            repo, quiet=quiet, endpoints=eps, speed_mb=cfg.speed_mb, io_timeout_s=cfg.io_timeout_s
        )
        sources = [ep for ep, _bps in order_sources(measured, min_mbps=cfg.min_mbps)] or eps
    else:
        sources = eps

    if cfg.disable_xet is not None:
        env_force_no_xet = bool(cfg.disable_xet)
        env_force_xet = not env_force_no_xet
    else:
        raw_xet = os.environ.get("HF_HUB_DISABLE_XET", "").strip().lower()
        env_force_no_xet = raw_xet in ("1", "true", "yes")
        env_force_xet = raw_xet in ("0", "false", "no")
    no_xet_fallback = env_force_no_xet

    last: Exception | None = None
    for i in range(1, max(1, int(tries)) + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError(f"{repo} download cancelled")
        for endpoint in sources:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError(f"{repo} download cancelled")
            ep_no_xet = no_xet_fallback or (not env_force_xet and "hf-mirror.com" in endpoint)
            try:
                path = download_source(
                    repo,
                    endpoint,
                    stall_s=cfg.stall_s,
                    quiet=quiet,
                    cancel_event=cancel_event,
                    disable_xet=ep_no_xet,
                    heartbeat_s=cfg.heartbeat_s,
                    trickle_min_mbps=cfg.trickle_min_mbps,
                    use_hf_transfer=cfg.use_hf_transfer,
                    max_workers=cfg.max_workers,
                )
                if not quiet:
                    print(runlog.ok(f"model {repo} ready ({endpoint})"), flush=True)
                return path
            except Exception as exc:
                last = exc
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError(f"{repo} download cancelled") from exc
                if not ep_no_xet:
                    no_xet_fallback = True
                    if not quiet:
                        print(
                            f"[model] source {endpoint} fast channel failed ({_brief(exc)}) -> retrying without Xet",
                            file=sys.stderr,
                            flush=True,
                        )
                    try:
                        path = download_source(
                            repo,
                            endpoint,
                            stall_s=cfg.stall_s,
                            quiet=quiet,
                            cancel_event=cancel_event,
                            disable_xet=True,
                            heartbeat_s=cfg.heartbeat_s,
                            trickle_min_mbps=cfg.trickle_min_mbps,
                            use_hf_transfer=cfg.use_hf_transfer,
                            max_workers=cfg.max_workers,
                        )
                        if not quiet:
                            print(runlog.ok(f"model {repo} ready ({endpoint}, no-xet)"), flush=True)
                        return path
                    except Exception as fb_exc:
                        last = fb_exc
                        if cancel_event is not None and cancel_event.is_set():
                            raise RuntimeError(f"{repo} download cancelled") from fb_exc
                if not quiet:
                    print(
                        f"[model] source {endpoint} unavailable: {_brief(last)} -> next source",
                        file=sys.stderr,
                        flush=True,
                    )
                    livelog.warn(f"model {repo} download ({endpoint}: {type(last).__name__})")
        if isinstance(last, SlowDownloadAbort) and is_cloud_fail_fast_slow(cfg.fail_fast_slow):
            raise SlowDownloadAbort(
                f"{repo} sustained cloud download below speed floor; aborting to stop billing: {_brief(last)}"
            ) from last
        if i < int(tries):
            delay = 3 if i == 1 else 8
            if cancel_event is not None:
                if cancel_event.wait(delay):
                    raise RuntimeError(f"{repo} download cancelled")
            else:
                time.sleep(delay)
    if not quiet:
        print(
            runlog.fail(f"model {repo} failed: {_brief(last) if last else 'unknown'}"),
            file=sys.stderr,
            flush=True,
        )
    raise RuntimeError(f"{repo} all sources failed: {_brief(last) if last else 'unknown'}")


def resolve_model_path(
    model_path: str | None,
    *,
    quiet: bool = False,
    tries: int = 3,
    config: DownloadConfig | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Resolve a local dir or HF repo ID to an on-disk directory (checking cache, then mirrors)."""
    cfg = config or DownloadConfig()
    default_p = cfg.default_model_path or ""
    if model_path is None:
        return default_p
    p = str(model_path)
    if os.path.isdir(p) or os.path.isfile(os.path.join(p, "config.json")):
        return p
    if not REPO_ID_RE.match(p):
        return default_p or p
    last: Exception | None = None
    for repo in repo_candidates(p, fallback_mirrors=cfg.fallback_mirrors, default_model_path=default_p):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError(f"{p} download cancelled")
        hit = cached_snapshot(repo)
        if hit:
            if repo != p and not quiet:
                print(f"[model] using cached mirror {repo} for {p}", file=sys.stderr)
            return hit
        try:
            path = fetch_repo(repo, tries=tries, quiet=quiet, cancel_event=cancel_event, config=cfg)
        except Exception as exc:
            last = exc
            if not quiet:
                print(f"[model] {repo} unavailable ({_brief(exc)}) -> next candidate", file=sys.stderr)
            continue
        if repo != p and not quiet:
            print(f"[model] resolved {p} via mirror {repo}", file=sys.stderr)
        return path
    raise RuntimeError(
        f"model {p} and fallback mirrors unavailable ({_brief(last) if last else 'no candidates'})"
    ) from last


def prefetch_reserve_gb(reserve_gb: float | None = None) -> float:
    if reserve_gb is not None:
        return max(0.0, float(reserve_gb))
    raw = _env_any("VR_PREFETCH_RESERVE_GB")
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_PREFETCH_RESERVE_GB


def _repo_total_bytes_from_endpoint(endpoint: str, repo: str, timeout: float) -> int:
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        info = HfApi(endpoint=endpoint).model_info(repo_id=repo, files_metadata=True, timeout=timeout)
        siblings = getattr(info, "siblings", None) or []
        total = sum(int(getattr(s, "size", 0) or 0) for s in siblings)
        if total > 0:
            return total
    except Exception:
        pass

    url = f"{endpoint.rstrip('/')}/api/models/{repo}?blobs=true"
    try:
        req = urllib.request.Request(url, headers=_hf_auth_headers())
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        total = 0
        for f in (info.get("siblings") or []):
            sz = f.get("size") or (f.get("lfs") or {}).get("size") or 0
            total += int(sz or 0)
        return total
    except Exception:
        return 0


def probe_model_size_bytes(
    model_path: str | None,
    *,
    timeout: float | None = None,
    config: DownloadConfig | None = None,
) -> dict[str, Any] | None:
    """Query remote model byte footprint without downloading weights."""
    cfg = config or DownloadConfig()
    default_p = cfg.default_model_path or ""
    if model_path is None:
        return {"repo": default_p, "cached": True, "total_bytes": 0, "existing_bytes": 0, "remaining_bytes": 0}
    p = str(model_path).strip()
    if os.path.isdir(p) or os.path.isfile(os.path.join(p, "config.json")) or not REPO_ID_RE.match(p):
        return {"repo": p, "cached": True, "total_bytes": 0, "existing_bytes": 0, "remaining_bytes": 0}

    io_timeout = cfg.io_timeout_s if timeout is None else float(timeout)
    eps = hf_endpoints(use_mirror=cfg.use_mirror)
    for repo in repo_candidates(p, fallback_mirrors=cfg.fallback_mirrors, default_model_path=default_p):
        hdir = hub_repo_dir(repo)
        existing = _dir_bytes(hdir) if os.path.isdir(hdir) else 0
        if cached_snapshot(repo):
            return {
                "repo": repo,
                "cached": True,
                "total_bytes": existing,
                "existing_bytes": existing,
                "remaining_bytes": 0,
            }
        try:
            probe_repo(repo, endpoints=eps)
        except Exception:
            continue
        for ep in eps:
            total = _repo_total_bytes_from_endpoint(ep, repo, io_timeout)
            if total > 0:
                return {
                    "repo": repo,
                    "cached": False,
                    "total_bytes": total,
                    "existing_bytes": existing,
                    "remaining_bytes": max(0, total - existing),
                }
    return None


def _disk_probe_dir(hub_dir: str | Path | None = None) -> str:
    if hub_dir:
        p = os.path.abspath(os.path.expanduser(str(hub_dir)))
    else:
        base = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
        p = os.path.join(base, "hub")
    os.makedirs(p, exist_ok=True)
    return p


def can_prefetch_model(
    model_path: str | None,
    *,
    hub_dir: str | Path | None = None,
    reserve_gb: float | None = None,
    config: DownloadConfig | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Check whether `model_path` fits with at least `reserve_gb` (default 10 GiB) free after download."""
    info = probe_model_size_bytes(model_path, config=config)
    if info is None:
        return False, "size_unknown", None
    if info["cached"]:
        return True, "already_cached", info

    probe_path = _disk_probe_dir(hub_dir)
    free_bytes = int(shutil.disk_usage(probe_path).free)
    res_gb = prefetch_reserve_gb(reserve_gb if reserve_gb is not None else (config.prefetch_reserve_gb if config else None))
    reserve_bytes = int(res_gb * float(1024**3))
    post_free_bytes = free_bytes - int(info["remaining_bytes"])
    enriched = {
        **info,
        "free_bytes": free_bytes,
        "post_free_bytes": post_free_bytes,
        "reserve_bytes": reserve_bytes,
    }
    if post_free_bytes >= reserve_bytes:
        return True, "ok", enriched
    return False, "insufficient_disk", enriched


def any_candidate_cached(
    model_path: str | None,
    *,
    fallback_mirrors: Mapping[str, Sequence[str]] | None = None,
) -> bool:
    """Return True if `model_path` is local or any mirror candidate already has a complete cache."""
    if not model_path:
        return True
    p = str(model_path).strip()
    if os.path.isdir(p) or os.path.isfile(os.path.join(p, "config.json")) or not REPO_ID_RE.match(p):
        return True
    return any(cached_snapshot(r) for r in repo_candidates(p, fallback_mirrors=fallback_mirrors))


def model_cache_dir_names(
    model_repo: str,
    *,
    fallback_mirrors: Mapping[str, Sequence[str]] | None = None,
) -> set[str]:
    """Return lowercase `models--*` HF Hub cache directory names for `model_repo` and its mirrors."""
    table = DEFAULT_FALLBACK_MIRRORS if fallback_mirrors is None else fallback_mirrors
    repos = [model_repo, *table.get(model_repo, ())]
    return {f"models--{str(r).strip().replace('/', '--')}".lower() for r in repos if str(r).strip()}


def _hf_hub_dir(hf_home: str | Path | None = None) -> Path:
    if hf_home is not None:
        return Path(hf_home) / "hub"
    env_hub = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_hub:
        return Path(env_hub)
    base = Path(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"))
    return base / "hub"


def resolve_hf_model_cache_root(
    path_or_repo: str | os.PathLike[str],
    *,
    hf_home: str | Path | None = None,
    fallback_mirrors: Mapping[str, Sequence[str]] | None = None,
) -> Path | None:
    """Resolve the `models--<org>--<repo>` HF Hub cache root (parent of `blobs/` & `snapshots/`).

    Accepts either:
      - A snapshot path returned by `resolve_model_path()` (e.g. `.../hub/models--Qwen--Qwen3.5-9B/snapshots/<rev>`),
        walking upward to `models--*` so deleting it reclaims the actual multi-GB `blobs/` files instead of
        only removing symlink stubs inside `snapshots/<rev>`.
      - A repo ID string (e.g. `'Qwen/Qwen3.5-9B'` or lowercase `'qwen/qwen3.5-9b'`), resolved case-insensitively
        against `HF_HUB_CACHE` / `HF_HOME/hub`.
    """
    raw = str(path_or_repo or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.exists():
        cur = p if p.is_dir() else p.parent
        for _ in range(5):
            if cur.name.startswith("models--") and (
                cur.parent.name == "hub"
                or (cur / "blobs").is_dir()
                or (cur / "snapshots").is_dir()
                or (cur / "refs").is_dir()
            ):
                return cur
            if cur.parent == cur:
                break
            cur = cur.parent
        return None

    hub_dir = _hf_hub_dir(hf_home)
    if not hub_dir.is_dir():
        return None
    targets = model_cache_dir_names(raw, fallback_mirrors=fallback_mirrors)
    if not targets:
        return None
    try:
        for d in sorted(hub_dir.iterdir()):
            if d.is_dir() and d.name.lower() in targets:
                return d
    except OSError:
        return None
    return None


def _dir_size_bytes_best_effort(root: Path) -> int:
    total = 0
    try:
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    if not os.path.islink(fp):
                        total += os.path.getsize(fp)
                except OSError:
                    continue
    except OSError:
        pass
    return total


def evict_hf_model_cache(
    path_or_repo: str | os.PathLike[str],
    *,
    hf_home: str | Path | None = None,
    allow_local: bool = False,
    fallback_mirrors: Mapping[str, Sequence[str]] | None = None,
    tag: str = "[model-raii]",
) -> list[str]:
    """Delete the full HF Hub `models--*` cache root (including `blobs/` & `snapshots/`) for one model.

    Automatically no-ops on local development machines (`velarun.host.detector.is_local()`) unless
    `allow_local=True` or `VR_ALLOW_LOCAL_MODEL_EVICT=1`, so cloud containers reclaim multi-GB disk
    space immediately on last-use without ever touching a developer's local HF cache.
    """
    if not allow_local and os.environ.get("VR_ALLOW_LOCAL_MODEL_EVICT", "0").strip() != "1":
        try:
            from velarun.host.detector import is_local

            if is_local():
                return []
        except Exception:
            return []

    raw = str(path_or_repo or "").strip()
    if not raw:
        return []

    roots: list[Path] = []
    seen: set[str] = set()
    direct = resolve_hf_model_cache_root(raw, hf_home=hf_home, fallback_mirrors=fallback_mirrors)
    if direct is not None and direct.is_dir():
        key = str(direct.resolve())
        seen.add(key)
        roots.append(direct)

    # Also match mirror cache dirs when caller passed a repo ID string
    if not Path(raw).exists():
        hub_dir = _hf_hub_dir(hf_home)
        if hub_dir.is_dir():
            targets = model_cache_dir_names(raw, fallback_mirrors=fallback_mirrors)
            try:
                for d in sorted(hub_dir.iterdir()):
                    if d.is_dir() and d.name.lower() in targets:
                        k = str(d.resolve())
                        if k not in seen:
                            seen.add(k)
                            roots.append(d)
            except OSError:
                pass

    if not roots:
        return []

    removed: list[str] = []
    reclaimed_b = 0
    hub_parent = roots[0].parent
    for r in roots:
        reclaimed_b += _dir_size_bytes_best_effort(r)
        shutil.rmtree(r, ignore_errors=True)
        if not r.exists():
            removed.append(r.name)

    if removed:
        try:
            free_gb = float(shutil.disk_usage(hub_parent).free) / float(1024**3)
        except OSError:
            free_gb = -1.0
        reclaimed_gb = float(reclaimed_b) / float(1024**3)
        free_s = f", free={free_gb:.1f} GiB" if free_gb >= 0.0 else ""
        print(
            f"{tag} evicted HF cache {removed} (~{reclaimed_gb:.2f} GiB reclaimed{free_s})",
            flush=True,
        )
    return removed


def prune_unused_hf_models(
    keep_models: Sequence[str],
    *,
    current_model: str = "",
    hf_home: str | Path | None = None,
    min_free_gb: float = 50.0,
    protected_dirs: set[str] | None = None,
    fallback_mirrors: Mapping[str, Sequence[str]] | None = None,
    tag: str = "[model-cache]",
) -> list[str]:
    """Delete HF Hub `models--*` caches not needed by `keep_models` (and force-prune if disk is low)."""
    base = Path(hf_home or os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"))
    hub_dir = base / "hub"
    if not hub_dir.is_dir():
        return []

    future_dirs: set[str] = set()
    for repo in keep_models:
        if repo:
            future_dirs |= model_cache_dir_names(repo, fallback_mirrors=fallback_mirrors)
    cur_dirs = model_cache_dir_names(current_model, fallback_mirrors=fallback_mirrors) if current_model else set()
    protected = {str(x).lower() for x in (protected_dirs or ())}

    removed: list[str] = []
    for d in sorted(hub_dir.iterdir()):
        if d.is_dir() and d.name.startswith("models--") and d.name.lower() not in future_dirs:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)

    try:
        free_gb = float(shutil.disk_usage(hub_dir).free) / float(1024**3)
    except OSError:
        free_gb = 999.0

    if free_gb < float(min_free_gb):
        for d in sorted(hub_dir.iterdir()):
            name_l = d.name.lower()
            if not (d.is_dir() and d.name.startswith("models--") and name_l not in cur_dirs):
                continue
            if name_l in protected and free_gb >= 10.0:
                continue
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
        try:
            free_gb = float(shutil.disk_usage(hub_dir).free) / float(1024**3)
        except OSError:
            pass

    if removed:
        print(
            f"{tag} pruned {len(removed)} stale HF model cache(s) {removed} "
            f"(free={free_gb:.1f} GiB in {hub_dir})",
            flush=True,
        )
    return removed


class AsyncModelPrefetcher:
    """Background prefetcher that probes and downloads the next model while current GPU work runs."""

    def __init__(
        self,
        *,
        hub_dir: str | Path | None = None,
        reserve_gb: float | None = None,
        poll_interval_s: float = 2.0,
        config: DownloadConfig | None = None,
        can_prefetch_fn: Callable[..., tuple[bool, str, dict[str, Any] | None]] | None = None,
        fetch_fn: Callable[..., str] | None = None,
        is_cached_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self._config = config or DownloadConfig()
        self._hub_dir = hub_dir
        self._reserve_gb = prefetch_reserve_gb(
            reserve_gb if reserve_gb is not None else self._config.prefetch_reserve_gb
        )
        self._poll_interval_s = max(0.01, float(poll_interval_s))
        self._can_prefetch_fn = can_prefetch_fn
        self._fetch_fn = fetch_fn
        self._is_cached_fn = is_cached_fn
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._target_model: str = ""
        self._target_candidates: set[str] = set()
        self._resolved_repo: str = ""
        self._resolved_path: str | None = None
        self._done_models: dict[str, str] = {}

    def _cands(self, model_path: str) -> list[str]:
        return repo_candidates(model_path, fallback_mirrors=self._config.fallback_mirrors)

    def _is_cached(self, model_path: str) -> bool:
        if self._is_cached_fn is not None:
            return bool(self._is_cached_fn(model_path))
        return any_candidate_cached(model_path, fallback_mirrors=self._config.fallback_mirrors)

    def _matches_target(self, model_path: str) -> bool:
        if not model_path or not self._target_model:
            return False
        if model_path == self._target_model or model_path == self._resolved_repo:
            return True
        return bool(set(self._cands(model_path)) & self._target_candidates)

    def protected_cache_dirs(self) -> set[str]:
        """Return lowercase `models--*` directory names that must not be pruned."""
        with self._lock:
            repos = set(self._target_candidates)
            if self._resolved_repo:
                repos.add(self._resolved_repo)
            for m in self._done_models:
                repos.update(self._cands(m))
        return {
            f"models--{str(r).strip().replace('/', '--')}".lower()
            for r in repos
            if str(r).strip() and "/" in str(r)
        }

    def start_for_next(self, *, current_model: str, next_model: str) -> bool:
        """Start background probe + download for `next_model` once `current_model` is on disk."""
        if _env_any("VR_ASYNC_MODEL_PREFETCH", default="1") == "0":
            return False
        nxt = str(next_model or "").strip()
        cur = str(current_model or "").strip()
        if not nxt or nxt == cur:
            return False
        if self._is_cached(nxt):
            return False

        with self._lock:
            if nxt in self._done_models:
                return False
            if self._thread is not None and self._thread.is_alive():
                if self._matches_target(nxt):
                    return True
                return False

            self._cancel_event = threading.Event()
            cancel_ev = self._cancel_event
            self._target_model = nxt
            self._target_candidates = set(self._cands(nxt))
            self._resolved_repo = ""
            self._resolved_path = None
            t = threading.Thread(
                target=self._run_worker,
                args=(cur, nxt, cancel_ev),
                name=f"vr-prefetch-{nxt.split('/')[-1]}",
                daemon=True,
            )
            self._thread = t
            t.start()
            return True

    def _run_worker(self, current_model: str, next_model: str, cancel_ev: threading.Event) -> None:
        while current_model and not cancel_ev.is_set():
            if self._is_cached(current_model):
                break
            cancel_ev.wait(self._poll_interval_s)

        if cancel_ev.is_set():
            return

        if self._can_prefetch_fn is not None:
            ok, reason, info = self._can_prefetch_fn(
                next_model, hub_dir=self._hub_dir, reserve_gb=self._reserve_gb
            )
        else:
            ok, reason, info = can_prefetch_model(
                next_model, hub_dir=self._hub_dir, reserve_gb=self._reserve_gb, config=self._config
            )
        if not ok:
            if reason == "insufficient_disk" and info is not None:
                rem_g = info["remaining_bytes"] / float(1024**3)
                free_g = info["free_bytes"] / float(1024**3)
                post_g = info["post_free_bytes"] / float(1024**3)
                res_g = info["reserve_bytes"] / float(1024**3)
                print(
                    f"[model-prefetch] skip {next_model}: needs {rem_g:.1f}G, free {free_g:.1f}G "
                    f"(post={post_g:.1f}G < {res_g:.1f}G reserve)",
                    flush=True,
                )
            else:
                print(f"[model-prefetch] skip {next_model}: {reason}", flush=True)
            return

        if reason == "already_cached":
            return

        repo = str((info or {}).get("repo") or next_model)
        with self._lock:
            self._resolved_repo = repo
        t0 = time.time()
        try:
            if self._fetch_fn is not None:
                path = self._fetch_fn(repo, tries=2, quiet=True, cancel_event=cancel_ev)
            else:
                path = fetch_repo(repo, tries=2, quiet=True, cancel_event=cancel_ev, config=self._config)
        except Exception as exc:
            if not cancel_ev.is_set():
                print(
                    runlog.fail(f"[model-prefetch] {next_model}: {_brief(exc)}"),
                    file=sys.stderr,
                    flush=True,
                )
            return

        elapsed = time.time() - t0
        with self._lock:
            self._resolved_path = path
            self._done_models[next_model] = path
        print(runlog.ok(f"[model-prefetch] {next_model} ready ({elapsed:.1f}s)"), flush=True)

    def wait_for(self, model_path: str) -> str | None:
        """If `model_path` is currently being prefetched, wait for completion and return its path."""
        m = str(model_path or "").strip()
        if not m:
            return None
        with self._lock:
            if m in self._done_models:
                return self._done_models[m]
            t = self._thread if (self._thread is not None and self._matches_target(m)) else None
        if t is not None and t.is_alive():
            t.join()
        with self._lock:
            return self._done_models.get(m) or self._resolved_path

    def cancel(self, timeout: float = 5.0) -> None:
        """Cancel any active prefetch subprocess/thread cleanly."""
        with self._lock:
            self._cancel_event.set()
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)


class ModelDownloader:
    """Stateful facade binding a `DownloadConfig` for clean project-level configuration."""

    def __init__(self, config: DownloadConfig | None = None) -> None:
        self.config = config or DownloadConfig()

    def repo_candidates(self, model_path: str | None) -> list[str]:
        return repo_candidates(
            model_path,
            fallback_mirrors=self.config.fallback_mirrors,
            default_model_path=self.config.default_model_path or "",
        )

    def resolve(self, model_path: str | None, *, quiet: bool = False, tries: int = 3) -> str:
        return resolve_model_path(model_path, quiet=quiet, tries=tries, config=self.config)

    def probe_size(self, model_path: str | None, *, timeout: float | None = None) -> dict[str, Any] | None:
        return probe_model_size_bytes(model_path, timeout=timeout, config=self.config)

    def can_prefetch(
        self,
        model_path: str | None,
        *,
        hub_dir: str | Path | None = None,
        reserve_gb: float | None = None,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        return can_prefetch_model(model_path, hub_dir=hub_dir, reserve_gb=reserve_gb, config=self.config)

    def prefetcher(
        self,
        *,
        hub_dir: str | Path | None = None,
        reserve_gb: float | None = None,
        poll_interval_s: float = 2.0,
    ) -> AsyncModelPrefetcher:
        return AsyncModelPrefetcher(
            hub_dir=hub_dir,
            reserve_gb=reserve_gb,
            poll_interval_s=poll_interval_s,
            config=self.config,
        )
