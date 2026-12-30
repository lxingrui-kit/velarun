#!/usr/bin/env python3
"""Canonical Colab runtime launcher & Google Drive sync engine (`velarun.host.colab_runner`).

Houses all pure-Python Colab orchestration logic that previously inflated notebook cells to 500+ lines:
  - Startup GPU orphan reaper (`pkill -9` + `nvidia-smi` compute-app PID kill & VRAM check).
  - `HF_TOKEN` injection from `google.colab.userdata` + `HF_XET_HIGH_PERFORMANCE=1` & `PYTORCH_CUDA_ALLOC_CONF`.
  - Thread-safe `PureDriveV3` Google Drive REST API v3 client (connection pooling, folder/file-ID caches).
  - Fast editable install of bundled `velarun`/`celeris`, warm-skipping pip deps, zero-compile `causal-conv1d`
    wheel lookup (Drive `_wheels` cache -> GitHub Release ABI wheel -> PyPI binary), and optional NLTK data.
  - Fail-fast whole-project AST static import preflight check in a fresh subprocess.
  - Automatic `RUN_ID` resume with parallel Drive download (never clobbering larger local `.partial.jsonl`).
  - Background incremental parallel Drive uploader (`*.json`, `*.jsonl`, `*.partial.jsonl`, `*.md`, `*.log`,
    `_vr_state/<RUN_ID>/perf_probe.md`, `perf_ticket.json`, `vr_*.log`) with benign ENOENT race protection.
  - ANSI-aware 140-char console line wrapping (zero truncation) + full untruncated `run.log` tee.
  - Isolated process group (`start_new_session=True`): `KeyboardInterrupt` cleanly `killpg`s the worker tree
    and keeps the Colab runtime alive; normal completion or unhandled error flushes Drive and calls
    `google.colab.runtime.unassign()`.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib
import importlib.metadata as importlib_metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

_ANSI_CLIP_RE = re.compile(r"\x1b\[[0-9;]*m")
_RETRY_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


def wrap_console_line(s: str, max_len: int = 140, *, indent: str = "  ") -> str:
    """Wrap long console line(s) onto indented continuation lines (ANSI-aware, zero truncation)."""
    from velarun.logging.runlog import wrap_line

    return wrap_line(s, max_len=max_len, indent=indent)


def clip_console_line(s: str, max_len: int = 140) -> str:
    """Wrap long console line(s) to `max_len` visible characters per line without dropping information."""
    return wrap_console_line(s, max_len=max_len)


def _cprint(msg: str) -> None:
    """Print console message wrapped to terminal width (zero truncation)."""
    print(wrap_console_line(str(msg)), flush=True)


class _StartupTimer:
    """Lightweight phase timer for `[StartupProfile]` top-K startup breakdown."""

    def __init__(self, *, t0: float | None = None) -> None:
        self.t0: float = float(t0) if t0 is not None else time.perf_counter()
        self.phases: dict[str, float] = {}
        self._lock = threading.Lock()

    def record(self, name: str, dt_s: float) -> None:
        k = str(name)
        with self._lock:
            self.phases[k] = self.phases.get(k, 0.0) + max(0.0, float(dt_s))

    def format_summary(self, *, label: str = "pre_launch", top_k: int = 6) -> str:
        total_s = max(0.001, time.perf_counter() - self.t0)
        with self._lock:
            items = sorted(self.phases.items(), key=lambda kv: -kv[1])
        shown = [(k, v) for k, v in items if v >= 0.05][: max(1, int(top_k))]
        if not shown and items:
            shown = items[: max(1, int(top_k))]
        bits = [f"{k}={v:.1f}s({100.0 * v / total_s:.0f}%)" for k, v in shown]
        top_s = ", ".join(bits) if bits else "none"
        return f"[StartupProfile] {label}={total_s:.1f}s | top: {top_s}"


class PureDriveV3:
    """Thread-safe pure-Python Google Drive REST API v3 client (zero `drive.mount`, zero `rclone`)."""

    def __init__(self, client_id: str, client_secret: str, refresh_token: str) -> None:
        self._client_id = str(client_id).strip()
        self._client_secret = str(client_secret).strip()
        self._refresh_token = str(refresh_token).strip()
        self._lock = threading.Lock()
        self._key_locks_guard = threading.Lock()
        self._key_locks: dict[tuple[str, str], threading.Lock] = {}
        self._token: str | None = None
        self._exp: float = 0.0
        self._folder_cache: dict[tuple[str, ...], str] = {}
        self._file_id_cache: dict[tuple[str, str], str] = {}
        self._tls = threading.local()

    def _session(self) -> Any:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            import requests

            sess = requests.Session()
            self._tls.session = sess
        return sess

    def _key_lock(self, key: tuple[str, str]) -> threading.Lock:
        with self._key_locks_guard:
            lk = self._key_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._key_locks[key] = lk
            return lk

    def _invalidate_token(self) -> None:
        with self._lock:
            self._token = None
            self._exp = 0.0

    def _headers(self, *, force_refresh: bool = False) -> dict[str, str]:
        with self._lock:
            now = time.time()
            if force_refresh or (not self._token) or now > self._exp - 120.0:
                import requests

                last_exc: Exception | None = None
                for attempt in range(5):
                    try:
                        r = requests.post(
                            "https://oauth2.googleapis.com/token",
                            data={
                                "client_id": self._client_id,
                                "client_secret": self._client_secret,
                                "refresh_token": self._refresh_token,
                                "grant_type": "refresh_token",
                            },
                            timeout=30,
                        )
                        if r.status_code in _RETRY_HTTP_CODES and attempt < 4:
                            time.sleep(min(15.0, 0.5 * (2**attempt) + random.uniform(0.0, 0.25)))
                            continue
                        r.raise_for_status()
                        d = r.json()
                        self._token = str(d["access_token"])
                        self._exp = time.time() + float(d.get("expires_in", 3600))
                        last_exc = None
                        break
                    except requests.RequestException as exc:
                        last_exc = exc
                        if attempt < 4:
                            time.sleep(min(15.0, 0.5 * (2**attempt) + random.uniform(0.0, 0.25)))
                if last_exc is not None:
                    raise last_exc
            return {"Authorization": f"Bearer {self._token}"}

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        max_attempts: int = 5,
        allow_404: bool = False,
        **kwargs: Any,
    ) -> Any:
        import requests

        sess = self._session()
        extra_hdrs = dict(headers) if headers else {}
        data_obj = kwargs.get("data")
        last_exc: Exception | None = None
        for attempt in range(max(1, int(max_attempts))):
            if attempt > 0 and data_obj is not None and hasattr(data_obj, "seek"):
                try:
                    data_obj.seek(0)
                except OSError:
                    pass
            req_hdrs = {**self._headers(force_refresh=(attempt > 0 and last_exc is None and False)), **extra_hdrs}
            try:
                r = sess.request(method, url, headers=req_hdrs, **kwargs)
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    time.sleep(min(15.0, 0.5 * (2**attempt) + random.uniform(0.0, 0.25)))
                    continue
                raise
            if r.status_code == 401 and attempt + 1 < max_attempts:
                self._invalidate_token()
                continue
            if r.status_code in _RETRY_HTTP_CODES and attempt + 1 < max_attempts:
                retry_after = r.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else (0.5 * (2**attempt) + random.uniform(0.0, 0.25))
                except ValueError:
                    delay = 0.5 * (2**attempt) + random.uniform(0.0, 0.25)
                time.sleep(min(15.0, max(0.1, delay)))
                continue
            if allow_404 and r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Drive request exhausted retries: {method} {url}")

    def list_children(
        self,
        parent_id: str,
        *,
        name: str | None = None,
        mime: str | None = None,
        order_by: str | None = "modifiedTime desc",
    ) -> list[dict[str, Any]]:
        q = [f"'{parent_id}' in parents", "trashed = false"]
        if name is not None:
            esc = name.replace("'", "\\'")
            q.append(f"name = '{esc}'")
        if mime is not None:
            q.append(f"mimeType = '{mime}'")
        out: list[dict[str, Any]] = []
        tok: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": " and ".join(q),
                "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,size)",
                "pageSize": 1000,
            }
            if order_by:
                params["orderBy"] = order_by
            if tok:
                params["pageToken"] = tok
            r = self._request_with_retry(
                "GET",
                "https://www.googleapis.com/drive/v3/files",
                params=params,
                timeout=30,
            )
            body = r.json()
            out.extend(body.get("files", []))
            tok = body.get("nextPageToken")
            if not tok:
                break
        return out

    def ensure_subpath(self, root_id: str, path_parts: Sequence[str]) -> str:
        """Ensure nested folder path under `root_id`, guarded by per-(parent_id, name) lock."""
        cur = str(root_id)
        acc: tuple[str, ...] = (cur,)
        for part_raw in path_parts:
            part = str(part_raw)
            if not part or part == ".":
                continue
            acc = acc + (part,)
            with self._lock:
                cached = self._folder_cache.get(acc)
            if cached is not None:
                cur = cached
                continue
            # Serialize lookup + creation for this exact (parent_id, folder_name) pair!
            with self._key_lock((cur, f"dir:{part}")):
                with self._lock:
                    cached = self._folder_cache.get(acc)
                if cached is not None:
                    cur = cached
                    continue
                hits = self.list_children(cur, name=part, mime="application/vnd.google-apps.folder")
                if hits:
                    cur = str(hits[0]["id"])
                else:
                    r = self._request_with_retry(
                        "POST",
                        "https://www.googleapis.com/drive/v3/files",
                        headers={"Content-Type": "application/json"},
                        json={
                            "name": part,
                            "mimeType": "application/vnd.google-apps.folder",
                            "parents": [cur],
                        },
                        timeout=30,
                    )
                    cur = str(r.json()["id"])
                with self._lock:
                    self._folder_cache[acc] = cur
        return cur

    def ensure_folder(self, path_parts: Sequence[str]) -> str:
        return self.ensure_subpath("root", path_parts)

    def download_file(self, file_id: str, dst_path: Path) -> None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        r = self._request_with_retry(
            "GET",
            f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media",
            stream=True,
            timeout=120,
        )
        tmp = dst_path.with_name(f"{dst_path.name}.{threading.get_ident()}.tmp")
        try:
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp, dst_path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def upload_or_update(self, parent_id: str, local_path: Path, remote_name: str | None = None) -> str:
        name = remote_name or local_path.name
        cache_key = (parent_id, name)

        def _patch_stream(file_id: str) -> Any:
            with open(local_path, "rb") as fh:
                return self._request_with_retry(
                    "PATCH",
                    f"https://www.googleapis.com/upload/drive/v3/files/{file_id}?uploadType=media",
                    headers={"Content-Type": "application/octet-stream"},
                    data=fh,
                    timeout=120,
                    allow_404=True,
                )

        with self._lock:
            fid = self._file_id_cache.get(cache_key)
        if fid is not None:
            r = _patch_stream(fid)
            if r.status_code != 404:
                return fid
            with self._lock:
                self._file_id_cache.pop(cache_key, None)
            fid = None

        # Serialize first-time lookup + creation per (parent_id, name) so concurrent threads never duplicate files!
        with self._key_lock(cache_key):
            with self._lock:
                fid = self._file_id_cache.get(cache_key)
            if fid is None:
                hits = self.list_children(parent_id, name=name)
                if hits:
                    fid = str(hits[0]["id"])
                    with self._lock:
                        self._file_id_cache[cache_key] = fid
            if fid is not None:
                r = _patch_stream(fid)
                if r.status_code != 404:
                    return fid
                with self._lock:
                    self._file_id_cache.pop(cache_key, None)

            # Two-step create + streaming media upload (zero full-file read_bytes() RAM spike!)
            # Only cache `new_fid` AFTER media upload succeeds, and delete ghost 0-byte Drive file on failure.
            r_meta = self._request_with_retry(
                "POST",
                "https://www.googleapis.com/drive/v3/files",
                headers={"Content-Type": "application/json"},
                json={"name": name, "parents": [parent_id]},
                timeout=30,
            )
            new_fid = str(r_meta.json()["id"])
            try:
                r_up = _patch_stream(new_fid)
                if r_up.status_code == 404:
                    raise RuntimeError(f"Drive file {new_fid} disappeared during media upload")
            except BaseException:
                with self._lock:
                    self._file_id_cache.pop(cache_key, None)
                try:
                    self._request_with_retry(
                        "DELETE",
                        f"https://www.googleapis.com/drive/v3/files/{new_fid}",
                        max_attempts=2,
                        allow_404=True,
                        timeout=15,
                    )
                except Exception:
                    pass
                raise
            with self._lock:
                self._file_id_cache[cache_key] = new_fid
            return new_fid


def _ancestor_pids() -> set[int]:
    try:
        from velarun.host.reap import _parents

        return set(_parents())
    except Exception:
        seen: set[int] = set()
        pid = os.getpid()
        while pid and pid not in seen:
            seen.add(pid)
            try:
                with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
                    fields = f.read().rsplit(")", 1)[1].split()
                pid = int(fields[1])
            except (OSError, IndexError, ValueError):
                break
        return seen


def _reap_pattern_safe(reap_pattern: str) -> list[int]:
    """Ancestor-safe `/proc` pattern reaper (never kills self or parent Jupyter/Colab kernel)."""
    if not reap_pattern:
        return []
    killed: list[int] = []
    if os.path.isdir("/proc"):
        skip = _ancestor_pids()
        try:
            pat = re.compile(reap_pattern)
        except re.error:
            pat = re.compile(re.escape(reap_pattern))
        try:
            entries = os.listdir("/proc")
        except OSError:
            entries = []
        for ent in entries:
            if not ent.isdigit():
                continue
            pid = int(ent)
            if pid <= 1 or pid in skip:
                continue
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as fh:
                    raw = fh.read()
                if not raw:
                    continue
                cmd = " ".join(a.decode("utf-8", "replace") for a in raw.split(b"\0") if a)
                if pat.search(cmd):
                    os.kill(pid, signal.SIGKILL)
                    killed.append(pid)
            except OSError:
                continue
        return killed
    subprocess.run(["pkill", "-9", "-f", reap_pattern], check=False)
    return killed


class ColabGpuBelowFloorError(RuntimeError):
    """Raised when a Colab runtime silently downgrades to a sub-L4 GPU (e.g. Tesla T4, 15 GiB, sm75)."""


def _parse_smi_gpu_line(out_s: str) -> dict[str, Any]:
    """Parse first line of `nvidia-smi --query-gpu=name,memory.used,memory.total,compute_cap --format=csv,noheader`."""
    info: dict[str, Any] = {"name": "", "total_vram_gb": None, "compute_cap": None, "sm_tag": None}
    if not out_s:
        return info
    first_ln = out_s.splitlines()[0].strip()
    parts = [p.strip() for p in first_ln.split(",")]
    if parts:
        info["name"] = parts[0]
    if len(parts) >= 2:
        m_used = re.search(r"([0-9]+(?:\.[0-9]+)?)", parts[1])
        if m_used:
            val_u = float(m_used.group(1))
            low_u1 = parts[1].lower()
            info["used_vram_gb"] = (val_u / 1024.0) if ("mib" in low_u1 or "mb" in low_u1) else val_u
    if len(parts) >= 3:
        m_tot = re.search(r"([0-9]+(?:\.[0-9]+)?)", parts[2])
        if m_tot:
            val = float(m_tot.group(1))
            low_u = parts[2].lower()
            info["total_vram_gb"] = (val / 1024.0) if ("mib" in low_u or "mb" in low_u or val > 512.0) else val
    if len(parts) >= 4 and "." in parts[3]:
        maj, min_ = parts[3].split(".", 1)
        if maj.isdigit() and min_.isdigit():
            info["compute_cap"] = (int(maj), int(min_))
            info["sm_tag"] = f"sm{maj}{min_}"
    return info


def _parse_compute_cap_str(raw: str, default: tuple[int, int]) -> tuple[int, int]:
    s = raw.strip().lower().lstrip("sm")
    if not s:
        return default
    if s in ("0", "0.0", "none", "off", "false"):
        return (0, 0)
    if "." in s:
        a, b = s.split(".", 1)
        if a.isdigit() and b.isdigit():
            return (int(a), int(b))
    elif s.isdigit():
        v = int(s)
        return (v // 10, v % 10) if v >= 10 else (v, 0)
    return default


def check_min_gpu_spec(
    *,
    gpu_info: Mapping[str, Any] | None = None,
    min_vram_gb: float = 20.0,
    min_compute_cap: tuple[int, int] = (8, 0),
    query_smi: bool = True,
) -> dict[str, Any]:
    """Fail-fast guard rejecting sub-L4 GPUs (e.g. Colab silently downgrading to Tesla T4 15 GiB / sm75).

    Physics-based floor (`vram >= 20.0 GiB` and `compute_cap >= 8.0` for native BF16 Tensor Cores):
      - Rejects Tesla T4 (15 GiB, sm75), V100 (16 GiB, sm70), P100 (16 GiB, sm60), K80.
      - Passes NVIDIA L4 (22.5 GiB, sm89), A100 (40/80 GiB, sm80), L40S (48 GiB, sm89),
        H100 (80 GiB, sm90), RTX PRO 6000 (96 GiB, sm120).
      - Override with `VR_ALLOW_SUB_L4=1`, `VR_MIN_GPU_VRAM_GB=0`, or `VR_MIN_COMPUTE_CAP=0`.
    """
    info: dict[str, Any] = dict(gpu_info) if gpu_info is not None else {}
    if not info and query_smi:
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            )
            info = _parse_smi_gpu_line(smi.stdout.strip())
        except OSError:
            info = {}

    if os.environ.get("VR_ALLOW_SUB_L4", "").strip().lower() in ("1", "true", "yes", "on"):
        return info

    eff_vram_floor = float(min_vram_gb)
    raw_vram_env = os.environ.get("VR_MIN_GPU_VRAM_GB", "").strip()
    if raw_vram_env:
        try:
            eff_vram_floor = float(raw_vram_env)
        except ValueError:
            pass
    eff_sm_floor = _parse_compute_cap_str(os.environ.get("VR_MIN_COMPUTE_CAP", ""), min_compute_cap)

    g_name = str(info.get("name") or "Unknown GPU")
    tot_gb = info.get("total_vram_gb")
    cc = info.get("compute_cap")
    reasons: list[str] = []
    if eff_vram_floor > 0.0 and isinstance(tot_gb, (int, float)) and float(tot_gb) < eff_vram_floor:
        reasons.append(f"vram={float(tot_gb):.1f}GiB < floor={eff_vram_floor:.1f}GiB")
    if eff_sm_floor > (0, 0) and isinstance(cc, tuple) and len(cc) == 2 and tuple(cc) < eff_sm_floor:
        reasons.append(f"compute_cap={cc[0]}.{cc[1]} < floor={eff_sm_floor[0]}.{eff_sm_floor[1]}")

    if reasons:
        cc_str = f"sm{cc[0]}{cc[1]} ({cc[0]}.{cc[1]})" if (isinstance(cc, tuple) and len(cc) == 2) else "unknown-sm"
        vram_str = f"{float(tot_gb):.1f} GiB" if isinstance(tot_gb, (int, float)) else "unknown-vram"
        msg = (
            f"[GPU Floor ABORT] Detected '{g_name}' ({vram_str}, {cc_str}) is below minimum Colab spec "
            f"({', '.join(reasons)}; L4+ >=20 GiB & Ampere+ sm80+ required). "
            "Aborting immediately before downloading deps/weights to avoid b1 crawl! "
            "(Set VR_ALLOW_SUB_L4=1 to explicitly allow sub-L4 GPUs.)"
        )
        _cprint(msg)
        raise ColabGpuBelowFloorError(msg)
    return info


_LAST_GPU_CLEAN_INFO: dict[str, Any] = {}


def _clean_gpu_orphans_with_info(reap_pattern: str, *, quiet: bool = False) -> tuple[str | None, dict[str, Any]]:
    killed_any = bool(_reap_pattern_safe(reap_pattern))
    gpu_pids = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()
    skip = _ancestor_pids()
    for line in gpu_pids:
        s = line.strip()
        if s.isdigit() and int(s) not in skip:
            try:
                os.kill(int(s), signal.SIGKILL)
                killed_any = True
            except OSError:
                pass
    if killed_any:
        time.sleep(1.0)
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    out_s = smi.stdout.strip()
    info = _parse_smi_gpu_line(out_s)
    _LAST_GPU_CLEAN_INFO.clear()
    _LAST_GPU_CLEAN_INFO.update(info)
    sm_tag: str | None = info.get("sm_tag")
    if out_s and not quiet:
        first_ln = out_s.splitlines()[0].strip()
        parts = [p.strip() for p in first_ln.split(",")]
        if len(parts) >= 4 and "." in parts[3]:
            _cprint(f"[GPU Clean Check] {', '.join(parts[:3])}")
        else:
            _cprint(f"[GPU Clean Check] {out_s}")
    return sm_tag, info


def clean_gpu_orphans(reap_pattern: str, *, quiet: bool = False) -> str | None:
    """Kill leftover GPU worker processes from a prior interrupted Colab cell run safely.

    Returns cached GPU compute capability tag (e.g. `'sm89'`) probed in the same `nvidia-smi` call.
    """
    sm_tag, _info = _clean_gpu_orphans_with_info(reap_pattern, quiet=quiet)
    return sm_tag


def inject_hf_token(*, quiet: bool = False) -> str:
    """Inject HF_TOKEN from Colab Secrets if available (no-op if already set or outside Colab).

    Returns `'env'`, `'secret'`, or `'missing'`.
    """
    existing = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    if existing:
        os.environ.setdefault("HF_TOKEN", existing)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", existing)
        return "env"
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        hf_tok = userdata.get("HF_TOKEN")
        if hf_tok:
            tok = str(hf_tok).strip()
            os.environ["HF_TOKEN"] = tok
            os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
            if not quiet:
                print("[HF] Injected HF_TOKEN from Colab Secrets.", flush=True)
            return "secret"
        return "missing"
    except Exception as exc:
        if not quiet:
            print(f"[HF] Note: HF_TOKEN secret not loaded ({exc}); proceeding with public access.", flush=True)
        return "missing"


def _is_pip_pkg_installed(pkg_spec: str) -> bool:
    """Fast check whether a simple PyPI package name is already installed (no subprocess)."""
    spec = str(pkg_spec).strip()
    if not spec or any(ch in spec for ch in ("=", "<", ">", "!", "@", "/", "\\", "[")):
        return False
    try:
        importlib_metadata.distribution(spec)
        return True
    except importlib_metadata.PackageNotFoundError:
        return False
    except Exception:
        return False


def _probe_torch_wheel_abi_subprocess() -> dict[str, Any] | None:
    """Probe PyTorch/CUDA wheel ABI tags in a short-lived subprocess (saves ~600 MB RAM in parent kernel!)."""
    code = (
        "import json, platform, sys, torch\n"
        "if not (torch.cuda.is_available() and getattr(torch.version, 'cuda', None)):\n"
        "    print('null'); raise SystemExit(0)\n"
        "py_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'\n"
        "cu_major = str(torch.version.cuda).split('.')[0]\n"
        "tp = str(torch.__version__).split('+')[0].split('.')\n"
        "torch_mm = f'{tp[0]}.{tp[1]}'\n"
        "cxx11_abi = bool(getattr(torch._C, '_GLIBCXX_USE_CXX11_ABI', True))\n"
        "cap_maj, cap_min = torch.cuda.get_device_capability(0)\n"
        "arch = f'linux_{platform.machine()}'\n"
        "print(json.dumps({'py_tag': py_tag, 'cu_major': cu_major, 'torch_mm': torch_mm, "
        "'cxx11_abi': cxx11_abi, 'cap_maj': cap_maj, 'cap_min': cap_min, 'arch': arch}))\n"
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if r.returncode != 0:
            return None
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return None
        data = json.loads(lines[-1])
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _try_fast_causal_conv1d_wheel(drive: PureDriveV3, project: str, work_root: Path) -> None:
    """Zero-compile binary wheel lookup: Drive `_wheels/<env_tag>` -> GitHub Release -> PyPI binary."""
    if importlib.util.find_spec("causal_conv1d") is not None:
        return
    try:
        import requests

        abi = _probe_torch_wheel_abi_subprocess()
        if not abi:
            return
        py_tag = str(abi["py_tag"])
        cu_major = str(abi["cu_major"])
        torch_mm = str(abi["torch_mm"])
        cxx11_abi = bool(abi["cxx11_abi"])
        abi_tag = "abi1" if cxx11_abi else "abi0"
        cap_maj = int(abi["cap_maj"])
        cap_min = int(abi["cap_min"])
        arch = str(abi["arch"])
        env_tag = f"{py_tag}_cu{cu_major}_torch{torch_mm}_{abi_tag}_sm{cap_maj}{cap_min}_{arch}"

        # 1) Drive _wheels/<env_tag>/ cache (~1.5s)
        try:
            wfid = drive.ensure_folder([project, "_wheels", env_tag])
            whls = [
                f for f in drive.list_children(wfid)
                if str(f.get("name", "")).endswith(".whl") and "causal_conv1d" in str(f.get("name", ""))
            ]
            if whls:
                dst_w = work_root / "_wheel_cache" / str(whls[0]["name"])
                drive.download_file(str(whls[0]["id"]), dst_w)
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(dst_w)],
                    check=False,
                )
                if importlib.util.find_spec("causal_conv1d") is not None:
                    return
        except Exception:
            pass

        # 2) Official GitHub Release ABI-exact prebuilt wheel (~3s)
        try:
            abi_tok = "cxx11abiTRUE" if cxx11_abi else "cxx11abiFALSE"
            want = (f"+cu{cu_major}torch{torch_mm}{abi_tok}", f"-{py_tag}-{py_tag}-{arch}.whl")
            r = requests.get("https://api.github.com/repos/Dao-AILab/causal-conv1d/releases/latest", timeout=15)
            if r.ok:
                for a in r.json().get("assets", []):
                    nm = str(a.get("name") or "")
                    url = str(a.get("browser_download_url") or "")
                    if url and all(tok in nm for tok in want):
                        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", url], check=False)
                        if importlib.util.find_spec("causal_conv1d") is not None:
                            return
        except Exception:
            pass
    except Exception:
        pass


def _is_editable_inside(pkg_name: str, expected_root: Path) -> bool:
    """Return True iff `pkg_name` is genuinely installed in site-packages pointing into `expected_root`.

    Must NOT be fooled by parent-process `sys.path` prepending OR a bundled `<pkg>.egg-info`
    sitting inside `expected_root/src` (used before `pip install -e`), so verify that:
      1. The distribution's own metadata dir lives OUTSIDE `expected_root` (i.e. in site-packages).
      2. Its `direct_url.json` or `locate_file(pkg_name)` resolves inside `expected_root`.
    """
    try:
        dist = importlib_metadata.distribution(pkg_name)
        exp = expected_root.resolve()
        dist_path = getattr(dist, "_path", None)
        if dist_path is not None:
            dp = Path(str(dist_path)).resolve()
            if dp == exp or exp in dp.parents:
                return False
        raw_du = dist.read_text("direct_url.json")
        if raw_du:
            du = json.loads(raw_du)
            url = str(du.get("url") or "")
            if url.startswith("file://"):
                from urllib.parse import unquote, urlparse
                from urllib.request import url2pathname

                p_du = Path(url2pathname(unquote(urlparse(url).path))).resolve()
                if p_du == exp or exp in p_du.parents:
                    return True
        loc = Path(str(dist.locate_file(pkg_name))).resolve()
        return loc == exp or exp in loc.parents
    except Exception:
        return False


def _check_triton_conv1d_ok() -> bool:
    """Instant zero-fork check for Celeris pure-Triton causal_conv1d readiness (0.01s, zero torch import)."""
    try:
        return (
            importlib.util.find_spec("triton") is not None
            and importlib.util.find_spec("celeris.triton_conv1d") is not None
        )
    except Exception:
        return False


def _check_triton_mamba2_ok() -> bool:
    """Instant zero-fork check for Celeris pure-Triton Mamba2 chunk scan readiness (0.01s, zero torch import)."""
    try:
        return (
            importlib.util.find_spec("triton") is not None
            and importlib.util.find_spec("celeris.triton_mamba2_chunk") is not None
        )
    except Exception:
        return False


def _probe_triton_cache_env_tag(*, sm_tag_hint: str | None = None) -> str | None:
    """Compute compact Triton cache env tag `<sm>_pt<torch_mm>_tr<triton_ver>` with zero parent CUDA memory."""
    sm_tag = str(sm_tag_hint or "").strip()
    if not sm_tag:
        try:
            r_smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            lines = [ln.strip() for ln in (r_smi.stdout or "").splitlines() if ln.strip()]
            if lines and "." in lines[0]:
                parts = lines[0].split(".", 1)
                if parts[0].isdigit() and parts[1].isdigit():
                    sm_tag = f"sm{parts[0]}{parts[1]}"
        except Exception:
            pass

    torch_mm = ""
    triton_ver = ""
    try:
        t_raw = importlib_metadata.version("torch").split("+", 1)[0]
        tp = t_raw.split(".")
        if len(tp) >= 2:
            torch_mm = f"{tp[0]}.{tp[1]}"
    except Exception:
        pass
    for _tr_dist in ("triton", "triton-windows"):
        try:
            triton_ver = importlib_metadata.version(_tr_dist).split("+", 1)[0]
            if triton_ver:
                break
        except Exception:
            continue

    if not (sm_tag and torch_mm and triton_ver):
        code = (
            "import json, torch, triton\n"
            "if not torch.cuda.is_available():\n"
            "    print('null'); raise SystemExit(0)\n"
            "maj, min_ = torch.cuda.get_device_capability(0)\n"
            "tp = str(torch.__version__).split('+')[0].split('.')\n"
            "tr = str(getattr(triton, '__version__', '')).split('+')[0]\n"
            "print(json.dumps({'sm': f'sm{maj}{min_}', 'torch_mm': f'{tp[0]}.{tp[1]}', 'triton_ver': tr}))\n"
        )
        try:
            r = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if r.returncode == 0:
                out_lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
                if out_lines:
                    d = json.loads(out_lines[-1])
                    if isinstance(d, dict):
                        sm_tag = sm_tag or str(d.get("sm") or "")
                        torch_mm = torch_mm or str(d.get("torch_mm") or "")
                        triton_ver = triton_ver or str(d.get("triton_ver") or "")
        except Exception:
            pass

    if not (sm_tag and torch_mm and triton_ver):
        return None
    raw_tag = f"{sm_tag}_pt{torch_mm}_tr{triton_ver}"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw_tag)


def _count_files_recursive(root: Path) -> int:
    if not root.is_dir():
        return 0
    cnt = 0
    for _dp, _dn, fns in os.walk(root):
        cnt += len(fns)
    return cnt


def _safe_extract_tar(tf: tarfile.TarFile, dst_dir: Path) -> None:
    if "filter" in inspect.signature(tf.extractall).parameters:
        tf.extractall(dst_dir, filter="data")
        return
    base = dst_dir.resolve()
    members = []
    for m in tf.getmembers():
        if m.issym() or m.islnk() or os.path.isabs(m.name):
            continue
        target = (base / m.name).resolve()
        if target == base or base in target.parents:
            members.append(m)
    tf.extractall(dst_dir, members=members)


def _fast_extract_tar_gz(tar_path: Path, dst_dir: Path) -> None:
    """Extract `.tar.gz` using native GNU `tar` on POSIX (10x faster on 10k+ Triton cache files), fallback to tarfile."""
    if os.name == "posix" and shutil.which("tar"):
        r = subprocess.run(
            ["tar", "-xzf", str(tar_path), "-C", str(dst_dir), "--no-same-owner"],
            capture_output=True,
            check=False,
        )
        if r.returncode == 0:
            return
    with tarfile.open(tar_path, "r:gz") as tf:
        _safe_extract_tar(tf, dst_dir)


def _restore_triton_cache(
    drive: PureDriveV3,
    project: str,
    work_root: Path,
    *,
    env_tag: str | None = None,
    sm_tag_hint: str | None = None,
    quiet: bool = False,
) -> dict[str, Any] | None:
    """Restore Drive-backed `TRITON_CACHE_DIR` from global `_shared_triton_cache/<env_tag>.tar.gz`
    (with automatic fallback migration from legacy `<project>/_triton_cache/`).
    """
    try:
        if env_tag:
            tag = env_tag
        elif sm_tag_hint:
            try:
                tag = _probe_triton_cache_env_tag(sm_tag_hint=sm_tag_hint)
            except TypeError:
                tag = _probe_triton_cache_env_tag()
        else:
            tag = _probe_triton_cache_env_tag()
        if not tag:
            return None
        # Share local Triton cache across projects on the same Colab VM (`/content/_vr_shared_triton_cache`)
        # when running under `/content/...`, while keeping custom `work_root` isolated in tests.
        wroot_p = Path(work_root)
        if os.name == "posix" and str(wroot_p).startswith("/content/"):
            cache_root = Path("/content/_vr_shared_triton_cache")
        else:
            cache_root = wroot_p / "_triton_cache"
        cache_dir = cache_root / tag
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(cache_dir)

        tar_name = f"{tag}.tar.gz"
        stamp_path = cache_dir / ".vr_drive_stamp.json"
        shared_fid = drive.ensure_folder(["_shared_triton_cache"])
        hits = drive.list_children(shared_fid, name=tar_name)
        source_scope = "_shared_triton_cache"
        if not hits and project:
            legacy_fid = drive.ensure_folder([project, "_triton_cache"])
            if legacy_fid != shared_fid:
                legacy_hits = drive.list_children(legacy_fid, name=tar_name)
                if legacy_hits:
                    hits = legacy_hits
                    source_scope = f"{project}/_triton_cache"
        restored = False
        skipped_warm = False
        t0 = time.perf_counter()
        if hits:
            remote_meta = hits[0]
            remote_sig = {
                "id": str(remote_meta.get("id") or ""),
                "modifiedTime": str(remote_meta.get("modifiedTime") or ""),
                "size": str(remote_meta.get("size") or ""),
            }
            local_sig: dict[str, Any] = {}
            if stamp_path.is_file():
                try:
                    local_sig = json.loads(stamp_path.read_text(encoding="utf-8"))
                except Exception:
                    local_sig = {}
            existing_local = _count_files_recursive(cache_dir) - (1 if stamp_path.is_file() else 0)
            if (
                existing_local > 0
                and local_sig.get("id") == remote_sig["id"]
                and local_sig.get("modifiedTime") == remote_sig["modifiedTime"]
                and local_sig.get("size") == remote_sig["size"]
            ):
                skipped_warm = True
            else:
                dl_tar = cache_root / f"{tag}.download.tar.gz"
                try:
                    drive.download_file(str(remote_meta["id"]), dl_tar)
                    _fast_extract_tar_gz(dl_tar, cache_dir)
                    restored = True
                    try:
                        stamp_path.write_text(json.dumps(remote_sig), encoding="utf-8")
                    except OSError:
                        pass
                finally:
                    try:
                        dl_tar.unlink(missing_ok=True)
                    except OSError:
                        pass
        initial_files = max(0, _count_files_recursive(cache_dir) - (1 if stamp_path.is_file() else 0))
        dt_tc = time.perf_counter() - t0
        if not quiet:
            if skipped_warm:
                _cprint(
                    f"[TritonCache] Warm local cache up-to-date ({initial_files} kernel file(s) for {tag}, "
                    f"{dt_tc:.2f}s) -> {cache_dir}"
                )
            elif restored:
                _cprint(
                    f"[TritonCache] Restored {initial_files} cached kernel file(s) for {tag} "
                    f"from {source_scope} in {dt_tc:.1f}s -> {cache_dir}"
                )
            else:
                _cprint(
                    f"[TritonCache] Cold cache initialized for {tag} -> {cache_dir} (local={initial_files} files)"
                )
        return {
            "env_tag": tag,
            "cache_dir": str(cache_dir),
            "cache_fid": shared_fid,
            "tar_name": tar_name,
            "initial_files": int(initial_files),
            "restored": bool(restored),
            "skipped_warm": bool(skipped_warm),
            "dt_s": round(float(dt_tc), 2),
            "migrated_from_legacy": bool(restored and source_scope != "_shared_triton_cache"),
        }
    except Exception as exc:
        print(f"[TritonCache] warn restore skipped: {exc}", flush=True)
        return None


def _save_triton_cache(
    drive: PureDriveV3,
    project: str,
    work_root: Path,
    meta: dict[str, Any] | None,
    *,
    max_bytes: int = 256 * 1024 * 1024,
) -> bool:
    """Persist updated `TRITON_CACHE_DIR` back to Drive if new kernels compiled and archive <= `max_bytes`."""
    if not meta:
        return False
    tmp_tar: Path | None = None
    try:
        tag = str(meta.get("env_tag") or "")
        cache_dir = Path(str(meta.get("cache_dir") or ""))
        if not tag or not cache_dir.is_dir():
            return False
        stamp_path = cache_dir / ".vr_drive_stamp.json"
        init_files = int(meta.get("initial_files") or 0)
        cur_files = max(0, _count_files_recursive(cache_dir) - (1 if stamp_path.is_file() else 0))
        if cur_files <= init_files and not bool(meta.get("migrated_from_legacy", False)):
            return False

        cache_root = cache_dir.parent
        cache_root.mkdir(parents=True, exist_ok=True)
        tmp_tar = cache_root / f"{tag}.upload.{os.getpid()}.tar.gz"
        with tarfile.open(tmp_tar, "w:gz") as tf:
            for fp in sorted(cache_dir.rglob("*")):
                if fp.is_file() and fp.name != ".vr_drive_stamp.json":
                    tf.add(fp, arcname=fp.relative_to(cache_dir).as_posix())
        tar_sz = int(tmp_tar.stat().st_size)
        if tar_sz > int(max_bytes):
            print(
                f"[TritonCache] Skip upload for {tag}: archive {tar_sz / float(1024**2):.1f} MiB "
                f"> {max_bytes / float(1024**2):.0f} MiB cap",
                flush=True,
            )
            return False
        cache_fid = str(meta.get("cache_fid") or "") or drive.ensure_folder(["_shared_triton_cache"])
        tar_name = str(meta.get("tar_name") or f"{tag}.tar.gz")
        drive.upload_or_update(cache_fid, tmp_tar, remote_name=tar_name)
        try:
            up_hits = drive.list_children(cache_fid, name=tar_name)
            if up_hits:
                stamp_path.write_text(
                    json.dumps(
                        {
                            "id": str(up_hits[0].get("id") or ""),
                            "modifiedTime": str(up_hits[0].get("modifiedTime") or ""),
                            "size": str(up_hits[0].get("size") or ""),
                        }
                    ),
                    encoding="utf-8",
                )
        except Exception:
            pass
        print(
            f"[TritonCache] Uploaded {cur_files} kernel file(s) (+{max(0, cur_files - init_files)} new, "
            f"{tar_sz / float(1024**2):.2f} MiB) -> gdrive:_shared_triton_cache/{tar_name}",
            flush=True,
        )
        return True
    except Exception as exc:
        print(f"[TritonCache] warn save skipped: {exc}", flush=True)
        return False
    finally:
        if tmp_tar is not None:
            try:
                tmp_tar.unlink(missing_ok=True)
            except OSError:
                pass


def _start_early_model_prefetch(
    model_id: str,
) -> tuple[threading.Thread, threading.Event] | None:
    """Launch non-blocking background HF snapshot download to overlap with startup I/O."""
    mid = str(model_id or "").strip()
    if not mid or os.path.isdir(mid):
        return None
    if os.environ.get("VR_COLAB_EARLY_PREFETCH", "1").strip() == "0":
        return None
    if importlib.util.find_spec("huggingface_hub") is None:
        return None

    cancel_ev = threading.Event()

    def _run() -> None:
        t0 = time.perf_counter()
        try:
            from velarun.models.download import resolve_model_path

            resolve_model_path(mid, quiet=True, tries=2, cancel_event=cancel_ev)
            if not cancel_ev.is_set():
                print(
                    f"[Prefetch] Early background prefetch ready for {mid} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        except Exception as exc:
            if not cancel_ev.is_set():
                print(f"[Prefetch] Early background prefetch note for {mid}: {exc}", flush=True)

    thr = threading.Thread(
        target=_run,
        name=f"vr-early-pf-{mid.split('/')[-1][:20]}",
        daemon=True,
    )
    thr.start()
    print(f"[Prefetch] Started early background prefetch for {mid}", flush=True)
    return thr, cancel_ev


def _refresh_editable_sys_path(work_root: Path | None = None) -> None:
    """Expose newly `pip install -e` PEP 660 `.pth` packages inside an already-running IPython kernel."""
    import site

    if work_root is not None:
        pp_parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        for pkg_name in ("velarun", "celeris"):
            src_d = work_root / pkg_name / "src"
            if src_d.is_dir():
                s = str(src_d.resolve())
                if s not in sys.path:
                    sys.path.insert(0, s)
                if s not in pp_parts:
                    pp_parts.insert(0, s)
        if pp_parts:
            os.environ["PYTHONPATH"] = os.pathsep.join(pp_parts)
    try:
        sp_dirs: list[str] = []
        if hasattr(site, "getsitepackages"):
            sp_dirs.extend(site.getsitepackages())
        if hasattr(site, "getusersitepackages"):
            usp = site.getusersitepackages()
            if isinstance(usp, str):
                sp_dirs.append(usp)
        for d in sp_dirs:
            if d and os.path.isdir(d):
                site.addsitedir(d)
    except Exception:
        pass
    importlib.invalidate_caches()


def install_runtime_deps(
    *,
    work_root: Path,
    drive: PureDriveV3,
    project: str,
    pip_pkgs: Sequence[str],
    extra_setup_py: str = "",
    timer: _StartupTimer | None = None,
    discovered_imports: Sequence[str] | None = None,
    quiet: bool = False,
    accel_out: dict[str, str] | None = None,
) -> list[str]:
    """Install bundled editable `velarun`/`celeris` + required PyPI packages + zero-compile accelerators.

    Returns discovered third-party imports under `work_root / project` so `preflight_check_imports`
    can reuse the AST scan without parsing the project tree twice.
    """
    t_ed = time.perf_counter()
    edit_pkgs = [
        p
        for name, p in (("velarun", work_root / "velarun"), ("celeris", work_root / "celeris"))
        if p.is_dir() and (p / "pyproject.toml").is_file() and not _is_editable_inside(name, p)
    ]
    if edit_pkgs:
        cmd_e = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation"]
        for p in edit_pkgs:
            cmd_e.extend(["-e", str(p)])
        subprocess.run(cmd_e, check=True)
    _refresh_editable_sys_path(work_root)
    if timer is not None:
        timer.record("pip_editable", time.perf_counter() - t_ed)

    t_ast = time.perf_counter()
    merged_pkgs: list[str] = [str(p).strip() for p in pip_pkgs if str(p).strip()]
    proj_dir = work_root / project
    cached_imports: list[str] = list(discovered_imports) if discovered_imports is not None else []
    if proj_dir.is_dir():
        try:
            from velarun.host.colab_cell import (
                _BUILTIN_OR_PREINSTALLED,
                _IMPORT_TO_PIP,
                discover_required_imports,
            )

            if not cached_imports:
                cached_imports = discover_required_imports(proj_dir)
            for mod in cached_imports:
                if mod in _BUILTIN_OR_PREINSTALLED:
                    continue
                pkg = _IMPORT_TO_PIP.get(mod, mod)
                if pkg not in merged_pkgs:
                    merged_pkgs.append(pkg)
        except Exception:
            pass
    if timer is not None:
        timer.record("ast_scan", time.perf_counter() - t_ast)

    t_pip = time.perf_counter()
    missing_pip = [p for p in merged_pkgs if not _is_pip_pkg_installed(p)]
    if missing_pip:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pip], check=True)
        importlib.invalidate_caches()
    if timer is not None:
        timer.record("pip_missing", time.perf_counter() - t_pip)

    t_acc = time.perf_counter()
    force_cc1d = os.environ.get("VR_FORCE_CAUSAL_CONV1D", "0").strip() == "1"
    triton_conv1d_ok = False if force_cc1d else _check_triton_conv1d_ok()
    if triton_conv1d_ok:
        if not quiet:
            _cprint("[Accel] celeris.triton_conv1d=ok -> skipping causal-conv1d wheel probe")
    else:
        _try_fast_causal_conv1d_wheel(drive, project, work_root)
        importlib.invalidate_caches()

    bin_targets: list[tuple[str, str]] = [("flashinfer", "flashinfer-python")]
    if not triton_conv1d_ok:
        bin_targets.insert(0, ("causal_conv1d", "causal-conv1d"))
    for mod_name, bin_pkg in bin_targets:
        if importlib.util.find_spec(mod_name) is None:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", bin_pkg],
                check=False,
            )
    importlib.invalidate_caches()

    if triton_conv1d_ok:
        st = {
            k: ("ok" if importlib.util.find_spec(k) else "skip")
            for k in ("fla", "liger_kernel", "causal_conv1d", "mamba_ssm", "flashinfer")
        }
        st["triton_conv1d"] = "ok"
        st["triton_mamba2"] = "ok" if _check_triton_mamba2_ok() else "skip"
        if accel_out is not None:
            accel_out.clear()
            accel_out.update(st)
        if not quiet:
            _cprint(f"[Accel] {st}")
    else:
        accel_chk = subprocess.run(
            [
                sys.executable,
                "-c",
                "import importlib.util as u, json\n"
                "st = {k: ('ok' if u.find_spec(k) else 'skip') for k in ('fla', 'liger_kernel', 'causal_conv1d', 'mamba_ssm', 'flashinfer')}\n"
                "try:\n"
                "    from celeris.triton_conv1d import triton_causal_conv1d_available as _tc\n"
                "    st['triton_conv1d'] = 'ok' if _tc() else 'skip'\n"
                "except Exception:\n"
                "    st['triton_conv1d'] = 'skip'\n"
                "try:\n"
                "    from celeris.triton_mamba2_chunk import triton_mamba2_chunk_scan_available as _tm\n"
                "    st['triton_mamba2'] = 'ok' if _tm() else 'skip'\n"
                "except Exception:\n"
                "    st['triton_mamba2'] = 'skip'\n"
                "print(json.dumps(st))\n",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        parsed_st: dict[str, str] | None = None
        try:
            raw_lines = [ln.strip() for ln in (accel_chk.stdout or "").splitlines() if ln.strip()]
            if raw_lines:
                obj = json.loads(raw_lines[-1])
                if isinstance(obj, dict):
                    parsed_st = {str(k): str(v) for k, v in obj.items()}
        except Exception:
            parsed_st = None
        if parsed_st is not None and accel_out is not None:
            accel_out.clear()
            accel_out.update(parsed_st)
        if not quiet:
            _cprint(f"[Accel] {parsed_st}" if parsed_st is not None else (accel_chk.stdout.strip() or accel_chk.stderr[:200]))
    if timer is not None:
        timer.record("accel_probe", time.perf_counter() - t_acc)

    t_nltk = time.perf_counter()
    if any(p.lower() == "nltk" for p in merged_pkgs):
        # Fast filesystem check avoids a 3-5s cold Python + nltk import on warm restarts
        nltk_roots = [
            Path.home() / "nltk_data",
            Path("/root/nltk_data"),
            Path("/usr/share/nltk_data"),
            Path("/usr/local/share/nltk_data"),
        ]
        env_nd = os.environ.get("NLTK_DATA", "").strip()
        if env_nd:
            nltk_roots = [Path(p) for p in env_nd.split(os.pathsep) if p] + nltk_roots
        has_punkt = any((r / "tokenizers" / "punkt" / "english.pickle").is_file() for r in nltk_roots)
        has_punkt_tab = any((r / "tokenizers" / "punkt_tab" / "english").is_dir() for r in nltk_roots)
        if not (has_punkt and has_punkt_tab):
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import nltk\n"
                    "for pkg, res in (('punkt', 'tokenizers/punkt/english.pickle'), ('punkt_tab', 'tokenizers/punkt_tab/english/')):\n"
                    "    try:\n"
                    "        nltk.data.find(res)\n"
                    "    except LookupError:\n"
                    "        nltk.download(pkg, quiet=True)\n",
                ],
                check=False,
            )
    if timer is not None:
        timer.record("nltk_check", time.perf_counter() - t_nltk)

    if extra_setup_py.strip():
        t_ex = time.perf_counter()
        subprocess.run([sys.executable, "-c", extra_setup_py.strip()], check=True)
        if timer is not None:
            timer.record("extra_setup", time.perf_counter() - t_ex)
    return cached_imports


def preflight_check_imports(
    proj_root: Path,
    *,
    cached_imports: Sequence[str] | None = None,
    verbose: bool | None = None,
) -> list[str]:
    """Fail-fast AST import verification across all project `.py` files (zero-fork in-process find_spec).

    Follows the Dark Cockpit Principle: silent on healthy package lists (1-line summary), loud on
    missing packages or high-risk GPU/engine bypass overrides. Set `VR_VERBOSE_STARTUP=1` for full
    import lists and folded low-risk pragmas.
    """
    _refresh_editable_sys_path(proj_root.parent)
    if cached_imports:
        req_sorted = sorted(set(str(x) for x in cached_imports))
    else:
        from velarun.host.colab_cell import discover_required_imports

        req_sorted = discover_required_imports(proj_root)
    missing = sorted(m for m in req_sorted if importlib.util.find_spec(m) is None)
    if missing:
        raise ModuleNotFoundError(f"[Preflight FAIL-FAST] Missing required packages before model load: {missing}")

    is_verbose = (
        os.environ.get("VR_VERBOSE_STARTUP", "").strip().lower() in ("1", "true", "yes")
        if verbose is None
        else bool(verbose)
    )
    audit_entries: list[Any] = []
    audit_ok = False
    try:
        from velarun.lint import format_bypass_audit_lines, scan_bypass_audit

        audit_entries = scan_bypass_audit([proj_root])
        audit_ok = True
    except Exception:
        audit_ok = False

    if is_verbose:
        _cprint(f"[Preflight OK] Verified {len(req_sorted)} required imports under {proj_root.name}: {req_sorted}")
        if audit_ok:
            for _aline in format_bypass_audit_lines(
                audit_entries,
                root=proj_root,
                max_items=20,
                prefix="[BypassAudit]",
                project_name=proj_root.name,
                show_low_risk=True,
            ):
                _cprint(_aline)
        return req_sorted

    high_bp = [e for e in audit_entries if getattr(e, "risk", "high") != "low"]
    low_bp = [e for e in audit_entries if getattr(e, "risk", "high") == "low"]
    if not audit_ok:
        _cprint(f"[Preflight OK] {len(req_sorted)} imports verified under {proj_root.name}")
    elif not audit_entries:
        _cprint(f"[Preflight OK] {len(req_sorted)} imports | 0 bypasses / overrides in {proj_root.name}")
    elif not high_bp:
        _cprint(
            f"[Preflight OK] {len(req_sorted)} imports | "
            f"0 GPU/engine overrides in {proj_root.name} ({len(low_bp)} low-risk cpu/io pragmas folded)"
        )
    else:
        _cprint(f"[Preflight OK] {len(req_sorted)} imports")
        for _aline in format_bypass_audit_lines(
            audit_entries,
            root=proj_root,
            max_items=20,
            prefix="[BypassAudit]",
            project_name=proj_root.name,
            show_low_risk=False,
        ):
            _cprint(_aline)
    return req_sorted


def resume_from_drive(
    drive: PureDriveV3,
    *,
    project: str,
    run_prefix: str,
    force_new_run: bool,
    work_root: Path,
    skip_resume_exts: Sequence[str] = (".log", ".md", ".pt"),
    skip_resume_names: Sequence[str] = (),
    timer: _StartupTimer | None = None,
    quiet: bool = False,
    stats_out: dict[str, Any] | None = None,
) -> tuple[str, str, Path, dict[str, tuple[int, int]]]:
    """Match or create `RUN_ID` on Drive and recursively restore checkpoints in parallel (up to 8 workers)."""
    t_list = time.perf_counter()
    runs_fid = drive.ensure_folder([project, "runs"])
    existing_runs = [
        f
        for f in drive.list_children(runs_fid, mime="application/vnd.google-apps.folder")
        if str(f["name"]).startswith(run_prefix)
    ]
    reused_run = bool(existing_runs and not force_new_run)
    if reused_run:
        run_id = str(existing_runs[0]["name"])
        run_remote_fid = str(existing_runs[0]["id"])
        if not quiet:
            _cprint(f"[Resume] Reusing latest Drive RUN_ID={run_id}")
    else:
        run_id = run_prefix + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_remote_fid = drive.ensure_folder([project, "runs", run_id])
        if not quiet:
            _cprint(f"[Resume] Created fresh RUN_ID={run_id}")

    out_dir = work_root / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    uploaded_sig: dict[str, tuple[int, int]] = {}
    remote_entries: list[tuple[str, dict[str, Any]]] = []
    seen_rels: set[str] = set()
    walk_lock = threading.Lock()

    _PRUNE_RESUME_DIRS = {"_vr_state", "__pycache__", ".git", ".tmp"}

    def _walk_remote(folder_id: str, rel_parts: tuple[str, ...]) -> None:
        try:
            children = drive.list_children(folder_id, order_by=None)
        except TypeError:
            children = drive.list_children(folder_id)
        seen_sub: set[str] = set()
        subdirs: list[tuple[str, tuple[str, ...]]] = []
        for rf in children:
            rname = str(rf.get("name") or "")
            if not rname or rname in seen_sub:
                continue
            seen_sub.add(rname)
            if rf.get("mimeType") == "application/vnd.google-apps.folder":
                sub_parts = rel_parts + (rname,)
                sub_fid = str(rf["id"])
                with drive._lock:
                    drive._folder_cache.setdefault((run_remote_fid, *sub_parts), sub_fid)
                if rname in _PRUNE_RESUME_DIRS:
                    continue
                subdirs.append((sub_fid, sub_parts))
                continue
            rel_posix = "/".join((*rel_parts, rname)) if rel_parts else rname
            with walk_lock:
                if rel_posix in seen_rels:
                    continue
                seen_rels.add(rel_posix)
                remote_entries.append((rel_posix, rf))
            with drive._lock:
                drive._file_id_cache.setdefault((folder_id, rname), str(rf["id"]))
        if len(subdirs) > 1:
            with ThreadPoolExecutor(max_workers=min(6, len(subdirs))) as ex_w:
                futs_w = [ex_w.submit(_walk_remote, sfid, sp) for sfid, sp in subdirs]
                for fw in as_completed(futs_w):
                    fw.result()
        elif len(subdirs) == 1:
            _walk_remote(subdirs[0][0], subdirs[0][1])

    _walk_remote(run_remote_fid, ())
    if timer is not None:
        timer.record("resume_list_remote", time.perf_counter() - t_list)

    skip_exts = tuple(str(x).lower() for x in skip_resume_exts)
    skip_names = set(str(x) for x in skip_resume_names)

    def _parse_drive_mtime(raw_ts: Any) -> float | None:
        if not raw_ts:
            return None
        try:
            s = str(raw_ts).strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except Exception:
            return None

    def _should_skip(rel_posix: str, rf: dict[str, Any]) -> bool:
        name = str(rf["name"])
        low = name.lower()
        if name == "run.log" or (name.startswith("vr_") and name.endswith(".log")):
            return True
        if name in skip_names or rel_posix in skip_names or any(low.endswith(ext) for ext in skip_exts):
            return True
        dst = out_dir / rel_posix
        rsize = int(rf["size"]) if rf.get("size") is not None else None
        if dst.is_file() and rsize is not None:
            st = dst.stat()
            lsize = st.st_size
            # Up-to-date identical size: skip download and mark already synced
            if lsize == rsize:
                uploaded_sig[rel_posix] = (st.st_mtime_ns, st.st_size)
                return True
            # Never overwrite a strictly larger local partial checkpoint (leave dirty so DriveSync pushes it!)
            if name.endswith(".partial.jsonl") and lsize > rsize:
                return True
            # Never overwrite a strictly larger OR strictly newer local .json / .jsonl with an older Drive copy!
            if name.endswith((".json", ".jsonl")):
                rmtime = _parse_drive_mtime(rf.get("modifiedTime"))
                if lsize > rsize or (rmtime is not None and st.st_mtime > rmtime + 1.0):
                    return True
        return False

    to_download = [(rel, rf) for rel, rf in remote_entries if not _should_skip(rel, rf)]
    res_n, res_bytes, dt_dl = 0, 0, 0.0
    if to_download:
        t0 = time.perf_counter()

        def _dl_one(entry: tuple[str, dict[str, Any]]) -> tuple[str, os.stat_result]:
            rel_posix, rf = entry
            dst = out_dir / rel_posix
            drive.download_file(str(rf["id"]), dst)
            return rel_posix, dst.stat()

        with ThreadPoolExecutor(max_workers=min(8, len(to_download))) as ex:
            futs = [ex.submit(_dl_one, entry) for entry in to_download]
            for f in as_completed(futs):
                rel_posix, st = f.result()
                uploaded_sig[rel_posix] = (st.st_mtime_ns, st.st_size)
                res_n += 1
                res_bytes += st.st_size
        dt_dl = time.perf_counter() - t0
        if timer is not None:
            timer.record("resume_download", dt_dl)
        if not quiet:
            _cprint(
                f"[Resume] Restored {res_n} file(s) ({res_bytes / 1024:.1f} KiB) in {dt_dl:.1f}s "
                f"(parallel x8, recursive, skipped {len(remote_entries) - len(to_download)} logs/up-to-date)"
            )

    if stats_out is not None:
        stats_out.clear()
        stats_out.update(
            {
                "reused": bool(reused_run),
                "run_id": run_id,
                "restored_files": int(res_n),
                "restored_bytes": int(res_bytes),
                "dt_s": round(float(dt_dl), 2),
                "skipped_files": int(len(remote_entries) - len(to_download)),
            }
        )

    return run_id, run_remote_fid, out_dir, uploaded_sig


class DriveSyncThread:
    """Background recursive incremental parallel uploader with silent ENOENT handling for finished `.partial.jsonl`."""

    def __init__(
        self,
        drive: PureDriveV3,
        *,
        out_dir: Path,
        run_id: str,
        run_remote_fid: str,
        uploaded_sig: dict[str, tuple[int, int]],
        interval_sec: int = 45,
    ) -> None:
        self._drive = drive
        self._out_dir = out_dir
        self._run_id = run_id
        self._run_remote_fid = run_remote_fid
        self._uploaded_sig = uploaded_sig
        self._interval_sec = max(5, int(interval_sec))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thr.start()

    def sync_once(self) -> None:
        # Each candidate: (local_path, sig_key, parent_rel_parts, remote_name)
        cands: list[tuple[Path, str, tuple[str, ...], str]] = []
        skip_dirs = {"__pycache__", ".git", ".tmp", "_vr_state"}
        try:
            for p in self._out_dir.rglob("*"):
                if not p.is_file():
                    continue
                try:
                    rel = p.relative_to(self._out_dir)
                except ValueError:
                    continue
                parts = rel.parts
                if any(part in skip_dirs or part.endswith(".tmp") for part in parts[:-1]):
                    continue
                if p.name.endswith(".tmp") or ".tmp." in p.name:
                    continue
                if p.suffix in (".json", ".jsonl", ".md", ".log") or p.name.endswith(".partial.jsonl"):
                    rel_posix = rel.as_posix()
                    cands.append((p, rel_posix, parts[:-1], p.name))
        except FileNotFoundError:
            pass

        vr_state = self._out_dir / "_vr_state" / self._run_id
        if vr_state.is_dir():
            try:
                for fp in vr_state.iterdir():
                    if fp.is_file() and (
                        fp.name in ("perf_probe.md", "perf_ticket.json") or fp.suffix == ".log"
                    ):
                        rname = f"vr_{fp.name}" if fp.suffix == ".log" else fp.name
                        cands.append((fp, rname, (), rname))
            except FileNotFoundError:
                pass

        dirty: list[tuple[Path, str, tuple[str, ...], str, tuple[int, int]]] = []
        with self._lock:
            for fp, sig_key, parent_parts, rname in cands:
                try:
                    st = fp.stat()
                except FileNotFoundError:
                    continue
                sig = (st.st_mtime_ns, st.st_size)
                if self._uploaded_sig.get(sig_key) != sig:
                    dirty.append((fp, sig_key, parent_parts, rname, sig))
        if not dirty:
            return

        def _up_one(item: tuple[Path, str, tuple[str, ...], str, tuple[int, int]]) -> None:
            fp, sig_key, parent_parts, rname, sig = item
            try:
                parent_fid = (
                    self._drive.ensure_subpath(self._run_remote_fid, parent_parts)
                    if parent_parts
                    else self._run_remote_fid
                )
                self._drive.upload_or_update(parent_fid, fp, remote_name=rname)
                with self._lock:
                    self._uploaded_sig[sig_key] = sig
            except FileNotFoundError:
                return
            except Exception as exc:
                print(f"[DriveSync] warn uploading {sig_key}: {exc}", flush=True)

        with ThreadPoolExecutor(max_workers=min(6, len(dirty))) as ex:
            for f in as_completed([ex.submit(_up_one, it) for it in dirty]):
                f.result()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_sec):
            self.sync_once()

    def stop_and_flush(self) -> None:
        self._stop.set()
        self._thr.join(timeout=5.0)
        self.sync_once()


def _has_resumed_result_files(out_dir: Path) -> bool:
    """Return True if `out_dir` contains non-internal checkpoint/result files (`*.json` / `*.partial.jsonl`)."""
    if not out_dir.is_dir():
        return False
    skip_dirs = {"_vr_state", "__pycache__", ".git", ".tmp"}
    try:
        for fp in out_dir.rglob("*"):
            if not fp.is_file():
                continue
            try:
                rel = fp.relative_to(out_dir)
            except ValueError:
                continue
            parts = rel.parts
            if any(p in skip_dirs or p.startswith(".") for p in parts[:-1]):
                continue
            name = fp.name
            if name.startswith(".") or name == "run.log" or name.endswith(".tmp") or ".tmp." in name:
                continue
            if (name.endswith(".json") or name.endswith(".partial.jsonl") or name.endswith(".jsonl")) and fp.stat().st_size > 0:
                return True
    except OSError:
        return False
    return False


def run_colab_launcher(
    *,
    project: str,
    bundle_name: str,
    entry_relpath: str,
    model_id: str,
    suites: str,
    run_prefix: str = "",
    force_new_run: bool = False,
    heartbeat_sec: int = 45,
    work_root: str | Path = "",
    oauth: Mapping[str, str],
    pip_pkgs: Sequence[str] = (),
    extra_setup_py: str = "",
    extra_cli_args: Sequence[str] = (),
    reap_pattern: str = "",
    skip_resume_exts: Sequence[str] = (".log", ".md", ".pt"),
    skip_resume_names: Sequence[str] = (),
    auto_unassign: bool = True,
    early_prefetch_model: bool = True,
    early_prefetch_model_fn: Callable[[Path], str | None] | None = None,
    triton_cache_sync: bool = True,
    min_gpu_vram_gb: float = 20.0,
    min_compute_cap: tuple[int, int] = (8, 0),
    cell_t0: float | None = None,
) -> int:
    """Execute the full managed Colab run lifecycle after the slim stub extracts the bundle."""
    _ = bundle_name
    t_launcher_start = time.perf_counter()
    st_timer = _StartupTimer(t0=cell_t0 if cell_t0 is not None else t_launcher_start)
    if cell_t0 is not None:
        st_timer.record("bundle_dl_extract", max(0.0, t_launcher_start - float(cell_t0)))

    proj = project.strip()
    prefix = (run_prefix or f"{proj.lower()}-").strip()
    if not prefix.endswith("-"):
        prefix += "-"
    entry_stem = Path(entry_relpath).stem
    reap_pat = reap_pattern.strip() or f"probe_.*\\.py|{entry_stem}|vr-par"
    wroot = Path(work_root) if work_root else Path(f"/content/{proj.lower()}_work")
    wroot.mkdir(parents=True, exist_ok=True)

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    if os.name == "posix" and os.environ.get("VR_DISABLE_MALLOC_HYGIENE", "0").strip() != "1":
        os.environ.setdefault("MALLOC_ARENA_MAX", "2")
        os.environ.setdefault("MALLOC_MMAP_THRESHOLD_", "524288")
    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

    verbose_st = os.environ.get("VR_VERBOSE_STARTUP", "").strip().lower() in ("1", "true", "yes")
    quiet_boot = not verbose_st

    t_p = time.perf_counter()
    _LAST_GPU_CLEAN_INFO.clear()
    try:
        sm_tag_hint = clean_gpu_orphans(reap_pat, quiet=quiet_boot)
    except TypeError:
        sm_tag_hint = clean_gpu_orphans(reap_pat)
    gpu_info_hint = dict(_LAST_GPU_CLEAN_INFO)
    st_timer.record("clean_gpu_orphans", time.perf_counter() - t_p)

    # Fail-fast before pip / Drive resume / model download if Colab silently downgraded to a sub-L4 GPU (e.g. Tesla T4)!
    if gpu_info_hint.get("name"):
        try:
            check_min_gpu_spec(
                gpu_info=gpu_info_hint,
                min_vram_gb=float(min_gpu_vram_gb),
                min_compute_cap=min_compute_cap,
                query_smi=False,
            )
        except ColabGpuBelowFloorError:
            if auto_unassign:
                print("[Colab] Auto-unassigning downgraded sub-L4 runtime cleanly...", flush=True)
                try:
                    from velarun.host.colab_watchdog import call_colab_runtime_unassign, unassign_runtime

                    ok_un, note = call_colab_runtime_unassign()
                    if not ok_un:
                        print(f"[Colab] direct unassign fallback ({note})", flush=True)
                        unassign_runtime(keep_pod=False)
                except Exception as exc:
                    print(f"[Colab] unassign failed (non-fatal): {exc}", flush=True)
            raise

    t_p = time.perf_counter()
    try:
        hf_status = inject_hf_token(quiet=quiet_boot)
    except TypeError:
        inject_hf_token()
        hf_status = "unknown"
    st_timer.record("inject_hf_token", time.perf_counter() - t_p)

    drive = PureDriveV3(
        client_id=oauth["client_id"],
        client_secret=oauth["client_secret"],
        refresh_token=oauth["refresh_token"],
    )

    want_triton_sync = (
        bool(triton_cache_sync)
        and os.environ.get("VR_TRITON_CACHE_SYNC", "1").strip() != "0"
    )
    triton_cache_meta: dict[str, Any] | None = None
    early_pf: tuple[threading.Thread, threading.Event] | None = None
    resume_stats: dict[str, Any] = {}
    accel_stats: dict[str, str] = {}

    try:
        # Overlap Drive checkpoint resume AND Triton kernel cache restore concurrently with
        # `install_runtime_deps` (2 independent Drive HTTP/extract lanes + 1 pip lane -> saves 40-80s on cold boot!).
        def _bg_resume() -> tuple[str, str, Path, dict[str, tuple[int, int]]]:
            try:
                return resume_from_drive(
                    drive,
                    project=proj,
                    run_prefix=prefix,
                    force_new_run=bool(force_new_run),
                    work_root=wroot,
                    skip_resume_exts=skip_resume_exts,
                    skip_resume_names=skip_resume_names,
                    timer=st_timer,
                    quiet=quiet_boot,
                    stats_out=resume_stats,
                )
            except TypeError:
                return resume_from_drive(
                    drive,
                    project=proj,
                    run_prefix=prefix,
                    force_new_run=bool(force_new_run),
                    work_root=wroot,
                    skip_resume_exts=skip_resume_exts,
                    skip_resume_names=skip_resume_names,
                    timer=st_timer,
                )

        def _bg_triton() -> dict[str, Any] | None:
            if want_triton_sync and importlib.util.find_spec("triton") is not None:
                t_tc = time.perf_counter()
                try:
                    res_tc = _restore_triton_cache(
                        drive, proj, wroot, sm_tag_hint=sm_tag_hint, quiet=quiet_boot
                    )
                except TypeError:
                    res_tc = _restore_triton_cache(drive, proj, wroot, sm_tag_hint=sm_tag_hint)
                st_timer.record("triton_cache_restore", time.perf_counter() - t_tc)
                return res_tc
            return None

        with ThreadPoolExecutor(max_workers=2) as _boot_ex:
            _resume_fut = _boot_ex.submit(_bg_resume)
            _triton_fut = _boot_ex.submit(_bg_triton)
            try:
                try:
                    discovered_imports = install_runtime_deps(
                        work_root=wroot,
                        drive=drive,
                        project=proj,
                        pip_pkgs=pip_pkgs,
                        extra_setup_py=extra_setup_py,
                        timer=st_timer,
                        quiet=quiet_boot,
                        accel_out=accel_stats,
                    )
                except TypeError:
                    discovered_imports = install_runtime_deps(
                        work_root=wroot,
                        drive=drive,
                        project=proj,
                        pip_pkgs=pip_pkgs,
                        extra_setup_py=extra_setup_py,
                        timer=st_timer,
                    )
            finally:
                run_id, run_remote_fid, out_dir, uploaded_sig = _resume_fut.result()
                triton_cache_meta = _triton_fut.result()

        # If triton wasn't installed prior to `install_runtime_deps` on a cold VM, restore cache now.
        if want_triton_sync and triton_cache_meta is None and importlib.util.find_spec("triton") is not None:
            t_p = time.perf_counter()
            try:
                triton_cache_meta = _restore_triton_cache(
                    drive, proj, wroot, sm_tag_hint=sm_tag_hint, quiet=quiet_boot
                )
            except TypeError:
                triton_cache_meta = _restore_triton_cache(drive, proj, wroot, sm_tag_hint=sm_tag_hint)
            st_timer.record("triton_cache_restore", time.perf_counter() - t_p)

        # Dark Cockpit 2-line deterministic Boot + Sync digest (replaces 10+ interleaved startup prints).
        if quiet_boot:
            gpu_nm = str(gpu_info_hint.get("name") or "GPU")
            tot_g = float(gpu_info_hint.get("total_vram_gb") or 0.0)
            used_g = float(gpu_info_hint.get("used_vram_gb") or 0.0)
            if tot_g > 0.0:
                free_g = max(0.0, tot_g - used_g)
                gpu_desc = (
                    f"{gpu_nm} ({used_g:.1f}/{tot_g:.1f}G used)"
                    if used_g >= 0.2
                    else f"{gpu_nm} ({free_g:.1f}G free)"
                )
            else:
                gpu_desc = gpu_nm
            run_mode_s = "resumed" if resume_stats.get("reused", True) else "fresh"
            hf_warn = " | HF_TOKEN=missing" if hf_status == "missing" else ""
            _cprint(f"[Boot] {proj} | {gpu_desc} | RUN_ID={run_id} ({run_mode_s}){hf_warn}")

            res_n = int(resume_stats.get("restored_files") or 0)
            res_b = int(resume_stats.get("restored_bytes") or 0)
            res_dt = float(resume_stats.get("dt_s") or 0.0)
            if res_n > 0:
                sz_s = (
                    f"{res_b / (1024 * 1024):.1f} MiB"
                    if res_b >= 1024 * 1024
                    else f"{res_b / 1024.0:.1f} KiB"
                )
                res_s = f"Resume {res_n}f ({sz_s}, {res_dt:.1f}s)"
            else:
                res_s = "Resume up-to-date"

            if triton_cache_meta:
                tc_n = int(triton_cache_meta.get("initial_files") or 0)
                tc_dt = float(triton_cache_meta.get("dt_s") or 0.0)
                if triton_cache_meta.get("skipped_warm"):
                    tc_s = f"TritonCache warm ({tc_n}k)"
                elif triton_cache_meta.get("restored"):
                    tc_s = f"TritonCache {tc_n}k ({tc_dt:.1f}s)"
                else:
                    tc_s = f"TritonCache cold ({tc_n}k)"
            else:
                tc_s = "TritonCache off"

            if accel_stats:
                ok_acc = [k for k, v in accel_stats.items() if v == "ok"]
                acc_s = f"Accel OK ({', '.join(ok_acc)})" if ok_acc else "Accel WARN (none active)"
            else:
                acc_s = "Accel checked"
            _cprint(f"[Sync] {res_s} | {tc_s} | {acc_s}")

        # Start early background model prefetch strictly AFTER `install_runtime_deps` and
        # `resume_from_drive`, overlapping with AST preflight.
        if early_prefetch_model:
            importlib.invalidate_caches()
            prefetch_mid: str | None = None
            if early_prefetch_model_fn is not None:
                try:
                    prefetch_mid = early_prefetch_model_fn(out_dir)
                except Exception as exc:
                    _cprint(
                        f"[Prefetch] early_prefetch_model_fn note ({exc}); skipping early prefetch"
                    )
                    prefetch_mid = None
                if not prefetch_mid and verbose_st:
                    _cprint("[Prefetch] Skipped early prefetch (early_prefetch_model_fn returned None)")
            else:
                has_resumed_ckpts = bool(uploaded_sig) or _has_resumed_result_files(out_dir)
                if has_resumed_ckpts:
                    if verbose_st:
                        _cprint(
                            f"[Prefetch] Skipped blind early prefetch of {model_id} on resumed run "
                            "(letting worker fetch only pending models)"
                        )
                else:
                    prefetch_mid = model_id
            if prefetch_mid:
                early_pf = _start_early_model_prefetch(prefetch_mid)

        t_p = time.perf_counter()
        if discovered_imports:
            try:
                preflight_check_imports(wroot / proj, cached_imports=discovered_imports, verbose=verbose_st)
            except TypeError:
                preflight_check_imports(wroot / proj)
        else:
            try:
                preflight_check_imports(wroot / proj, verbose=verbose_st)
            except TypeError:
                preflight_check_imports(wroot / proj)
        st_timer.record("preflight_ast", time.perf_counter() - t_p)
    except BaseException:
        if early_pf is not None:
            pf_thr, pf_cancel = early_pf
            pf_cancel.set()
            pf_thr.join(timeout=5.0)
        raise

    # Await / cancel early prefetch cleanly BEFORE spawning child process so parent and child
    # never contend on HuggingFace cache `.lock` files!
    if early_pf is not None:
        t_p = time.perf_counter()
        pf_thr, pf_cancel = early_pf
        pf_thr.join(timeout=2.0)
        if pf_thr.is_alive():
            pf_cancel.set()
            pf_thr.join(timeout=10.0)
        st_timer.record("early_prefetch_wait", time.perf_counter() - t_p)
        early_pf = None

    pre_launch_dt = max(0.0, time.perf_counter() - st_timer.t0)
    pre_launch_msg = st_timer.format_summary(label="pre_launch", top_k=6)
    try:
        slow_st_thr = float(os.environ.get("VR_SLOW_STARTUP_SEC", "") or 180.0)
    except ValueError:
        slow_st_thr = 180.0
    if verbose_st:
        _cprint(pre_launch_msg)
    elif slow_st_thr > 0.0 and pre_launch_dt >= slow_st_thr:
        _cprint(f"[WARN] slow pre_launch ({pre_launch_dt:.1f}s >= {slow_st_thr:.0f}s) — details in run.log")

    syncer = DriveSyncThread(
        drive,
        out_dir=out_dir,
        run_id=run_id,
        run_remote_fid=run_remote_fid,
        uploaded_sig=uploaded_sig,
        interval_sec=heartbeat_sec,
    )
    syncer.start()

    log_path = out_dir / "run.log"
    entry_path = wroot / entry_relpath
    if not entry_path.is_file() and (wroot / proj / entry_relpath).is_file():
        entry_path = wroot / proj / entry_relpath
    cmd = [
        sys.executable,
        "-u",
        str(entry_path),
        "--model-id",
        str(model_id),
        "--out-dir",
        str(out_dir),
        "--run-id",
        run_id,
        "--suites",
        str(suites),
        *[str(x) for x in extra_cli_args],
    ]
    if verbose_st:
        print(clip_console_line("[Launch] " + " ".join(cmd)), flush=True)
    else:
        extra_s = (" " + " ".join(str(x) for x in extra_cli_args)) if extra_cli_args else ""
        print(
            clip_console_line(f"[Launch] {entry_path.name} --model {model_id} --suites {suites}{extra_s}"),
            flush=True,
        )

    user_stopped = False
    rc = -1
    proc: subprocess.Popen[str] | None = None
    try:
        with open(log_path, "a", encoding="utf-8") as logf:
            logf.write(f"\n===== RUN {run_id} START {datetime.now(timezone.utc).isoformat()} =====\n")
            logf.write(pre_launch_msg + "\n")
            logf.flush()
            spawn_t0 = time.perf_counter()
            first_active_logged = False
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(clip_console_line(line))
                sys.stdout.flush()
                logf.write(line)
                logf.flush()
                if not first_active_logged and (
                    "[celeris] plan(" in line
                    or "[StartupProfile] job=" in line
                ):
                    first_active_logged = True
                    now_act = time.perf_counter()
                    boot_s = now_act - spawn_t0
                    tot_s = now_act - st_timer.t0
                    act_msg = f"[StartupProfile] worker_boot={boot_s:.1f}s total_to_active={tot_s:.1f}s"
                    if verbose_st:
                        _cprint(act_msg)
                    elif slow_st_thr > 0.0 and boot_s >= slow_st_thr:
                        _cprint(f"[WARN] slow worker_boot ({boot_s:.1f}s >= {slow_st_thr:.0f}s) — details in run.log")
                    logf.write(act_msg + "\n")
                    logf.flush()
            rc = proc.wait()
            logf.write(f"===== RUN {run_id} END rc={rc} {datetime.now(timezone.utc).isoformat()} =====\n")
            logf.flush()
        if rc != 0:
            raise RuntimeError(f"{entry_relpath} exited with rc={rc}")
        return 0
    except KeyboardInterrupt:
        user_stopped = True
        print("\n[Colab] Interrupted by user — terminating entire worker process group cleanly...", flush=True)
        if early_pf is not None:
            early_pf[1].set()
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        _reap_pattern_safe(reap_pat)
        print("[Colab] Worker tree cleaned — flushing Drive uploads and KEEPING runtime alive.", flush=True)
        return 130
    finally:
        if early_pf is not None:
            pf_thr, pf_cancel = early_pf
            pf_cancel.set()
            pf_thr.join(timeout=5.0)
        syncer.stop_and_flush()
        print(f"[Drive] Final sync complete -> gdrive:{proj}/runs/{run_id}", flush=True)
        if triton_cache_meta is not None and not user_stopped:
            _save_triton_cache(drive, proj, wroot, triton_cache_meta)
        if auto_unassign and not user_stopped:
            print("[Colab] Auto-unassigning runtime cleanly...", flush=True)
            sync_fn = getattr(os, "sync", None)
            if callable(sync_fn):
                try:
                    sync_fn()
                except OSError:
                    pass
            try:
                from velarun.host.colab_watchdog import call_colab_runtime_unassign, unassign_runtime

                ok_un, note = call_colab_runtime_unassign()
                if not ok_un:
                    print(f"[Colab] direct unassign fallback ({note})", flush=True)
                    unassign_runtime(keep_pod=False)
            except Exception as exc:
                print(f"[Colab] unassign skipped: {exc}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute a managed Colab session via velarun.host.colab_runner.")
    ap.add_argument("--config-json", required=True, help="Path to JSON config dict for run_colab_launcher")
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
    return int(run_colab_launcher(**cfg))


if __name__ == "__main__":
    raise SystemExit(main())
