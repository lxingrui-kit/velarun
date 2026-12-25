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
  - ANSI-aware 140-char console clipping + full untruncated `run.log` tee.
  - Isolated process group (`start_new_session=True`): `KeyboardInterrupt` cleanly `killpg`s the worker tree
    and keeps the Colab runtime alive; normal completion or unhandled error flushes Drive and calls
    `google.colab.runtime.unassign()`.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.metadata as importlib_metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence

_ANSI_CLIP_RE = re.compile(r"\x1b\[[0-9;]*m")


def clip_console_line(s: str, max_len: int = 140) -> str:
    """Truncate a single console line to `max_len` visible characters while preserving ANSI codes."""
    nl = s.endswith("\n")
    body = s.rstrip("\r\n")
    if len(_ANSI_CLIP_RE.sub("", body)) <= max_len:
        return s
    budget = max(1, int(max_len) - 3)
    out: list[str] = []
    vis = 0
    saw_ansi = False
    pos = 0
    for m in _ANSI_CLIP_RE.finditer(body):
        seg = body[pos : m.start()]
        if seg:
            take = min(len(seg), budget - vis)
            if take > 0:
                out.append(seg[:take])
                vis += take
            if vis >= budget:
                break
        out.append(m.group(0))
        saw_ansi = True
        pos = m.end()
    if vis < budget and pos < len(body):
        out.append(body[pos : pos + (budget - vis)])
    return "".join(out) + "..." + ("\x1b[0m" if saw_ansi else "") + ("\n" if nl else "")


class PureDriveV3:
    """Thread-safe pure-Python Google Drive REST API v3 client (zero `drive.mount`, zero `rclone`)."""

    def __init__(self, client_id: str, client_secret: str, refresh_token: str) -> None:
        self._client_id = str(client_id).strip()
        self._client_secret = str(client_secret).strip()
        self._refresh_token = str(refresh_token).strip()
        self._lock = threading.Lock()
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

    def _headers(self) -> dict[str, str]:
        with self._lock:
            now = time.time()
            if not self._token or now > self._exp - 120.0:
                import requests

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
                r.raise_for_status()
                d = r.json()
                self._token = str(d["access_token"])
                self._exp = now + float(d.get("expires_in", 3600))
            return {"Authorization": f"Bearer {self._token}"}

    def list_children(
        self,
        parent_id: str,
        *,
        name: str | None = None,
        mime: str | None = None,
    ) -> list[dict[str, Any]]:
        q = [f"'{parent_id}' in parents", "trashed = false"]
        if name is not None:
            esc = name.replace("'", "\\'")
            q.append(f"name = '{esc}'")
        if mime is not None:
            q.append(f"mimeType = '{mime}'")
        out: list[dict[str, Any]] = []
        tok: str | None = None
        sess = self._session()
        while True:
            params: dict[str, Any] = {
                "q": " and ".join(q),
                "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,size)",
                "orderBy": "modifiedTime desc",
                "pageSize": 500,
            }
            if tok:
                params["pageToken"] = tok
            r = sess.get(
                "https://www.googleapis.com/drive/v3/files",
                headers=self._headers(),
                params=params,
                timeout=30,
            )
            r.raise_for_status()
            body = r.json()
            out.extend(body.get("files", []))
            tok = body.get("nextPageToken")
            if not tok:
                break
        return out

    def ensure_folder(self, path_parts: Sequence[str]) -> str:
        cur = "root"
        acc: tuple[str, ...] = ()
        sess = self._session()
        for part in path_parts:
            acc = acc + (str(part),)
            with self._lock:
                cached = self._folder_cache.get(acc)
            if cached is not None:
                cur = cached
                continue
            hits = self.list_children(cur, name=str(part), mime="application/vnd.google-apps.folder")
            if hits:
                cur = str(hits[0]["id"])
            else:
                r = sess.post(
                    "https://www.googleapis.com/drive/v3/files",
                    headers={**self._headers(), "Content-Type": "application/json"},
                    json={
                        "name": str(part),
                        "mimeType": "application/vnd.google-apps.folder",
                        "parents": [cur],
                    },
                    timeout=30,
                )
                r.raise_for_status()
                cur = str(r.json()["id"])
            with self._lock:
                self._folder_cache[acc] = cur
        return cur

    def download_file(self, file_id: str, dst_path: Path) -> None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        sess = self._session()
        r = sess.get(
            f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media",
            headers=self._headers(),
            stream=True,
            timeout=120,
        )
        r.raise_for_status()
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
        data = local_path.read_bytes()
        sess = self._session()
        cache_key = (parent_id, name)
        with self._lock:
            fid = self._file_id_cache.get(cache_key)
        if fid is None:
            hits = self.list_children(parent_id, name=name)
            if hits:
                fid = str(hits[0]["id"])
                with self._lock:
                    self._file_id_cache[cache_key] = fid
        if fid is not None:
            r = sess.patch(
                f"https://www.googleapis.com/upload/drive/v3/files/{fid}?uploadType=media",
                headers={**self._headers(), "Content-Type": "application/octet-stream"},
                data=data,
                timeout=120,
            )
            if r.status_code != 404:
                r.raise_for_status()
                return fid
            with self._lock:
                self._file_id_cache.pop(cache_key, None)
        boundary = "===VR_COLAB_BOUNDARY==="
        meta = json.dumps({"name": name, "parents": [parent_id]}).encode("utf-8")
        body = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode()
            + meta
            + f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n".encode()
            + data
            + f"\r\n--{boundary}--\r\n".encode()
        )
        r = sess.post(
            "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart",
            headers={**self._headers(), "Content-Type": f"multipart/related; boundary={boundary}"},
            data=body,
            timeout=120,
        )
        r.raise_for_status()
        new_fid = str(r.json()["id"])
        with self._lock:
            self._file_id_cache[cache_key] = new_fid
        return new_fid


def clean_gpu_orphans(reap_pattern: str) -> None:
    """Kill leftover GPU worker processes from a prior interrupted Colab cell run."""
    if reap_pattern:
        subprocess.run(["pkill", "-9", "-f", reap_pattern], check=False)
    gpu_pids = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()
    my_pid = os.getpid()
    for line in gpu_pids:
        s = line.strip()
        if s.isdigit() and int(s) != my_pid:
            try:
                os.kill(int(s), signal.SIGKILL)
            except OSError:
                pass
    time.sleep(1.0)
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if smi.stdout.strip():
        print("[GPU Clean Check]", smi.stdout.strip(), flush=True)


def inject_hf_token() -> None:
    """Inject HF_TOKEN from Colab Secrets if available (no-op outside Colab)."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        hf_tok = userdata.get("HF_TOKEN")
        if hf_tok:
            tok = str(hf_tok).strip()
            os.environ["HF_TOKEN"] = tok
            os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
            print("[HF] Injected HF_TOKEN from Colab Secrets.", flush=True)
    except Exception as exc:
        print(f"[HF] Note: HF_TOKEN secret not loaded ({exc}); proceeding with public access.", flush=True)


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


def _try_fast_causal_conv1d_wheel(drive: PureDriveV3, project: str, work_root: Path) -> None:
    """Zero-compile binary wheel lookup: Drive `_wheels/<env_tag>` -> GitHub Release -> PyPI binary."""
    if importlib.util.find_spec("causal_conv1d") is not None:
        return
    try:
        import requests
        import torch

        if not (torch.cuda.is_available() and getattr(torch.version, "cuda", None)):
            return
        py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        cu_major = str(torch.version.cuda).split(".")[0]
        t_parts = str(torch.__version__).split("+")[0].split(".")
        torch_mm = f"{t_parts[0]}.{t_parts[1]}"
        cxx11_abi = bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True))
        abi_tag = "abi1" if cxx11_abi else "abi0"
        cap_maj, cap_min = torch.cuda.get_device_capability(0)
        arch = f"linux_{platform.machine()}"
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


def install_runtime_deps(
    *,
    work_root: Path,
    drive: PureDriveV3,
    project: str,
    pip_pkgs: Sequence[str],
    extra_setup_py: str = "",
) -> None:
    """Install bundled editable `velarun`/`celeris` + required PyPI packages + zero-compile accelerators."""
    edit_pkgs = [
        p for p in (work_root / "velarun", work_root / "celeris")
        if p.is_dir() and (p / "pyproject.toml").is_file()
    ]
    if edit_pkgs:
        cmd_e = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation"]
        for p in edit_pkgs:
            cmd_e.extend(["-e", str(p)])
        subprocess.run(cmd_e, check=True)

    merged_pkgs: list[str] = [str(p).strip() for p in pip_pkgs if str(p).strip()]
    proj_dir = work_root / project
    if proj_dir.is_dir():
        try:
            from velarun.host.colab_cell import discover_required_pip_packages

            for pkg in discover_required_pip_packages(proj_dir):
                if pkg not in merged_pkgs:
                    merged_pkgs.append(pkg)
        except Exception:
            pass

    missing_pip = [p for p in merged_pkgs if not _is_pip_pkg_installed(p)]
    if missing_pip:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pip], check=True)

    _try_fast_causal_conv1d_wheel(drive, project, work_root)
    for mod_name, bin_pkg in (("causal_conv1d", "causal-conv1d"), ("flashinfer", "flashinfer-python")):
        if importlib.util.find_spec(mod_name) is None:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", bin_pkg],
                check=False,
            )

    accel_chk = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.util as u\n"
            "st = {k: ('ok' if u.find_spec(k) else 'skip') for k in ('fla', 'liger_kernel', 'causal_conv1d', 'flashinfer')}\n"
            "try:\n"
            "    from celeris.triton_conv1d import triton_causal_conv1d_available as _tc\n"
            "    st['triton_conv1d'] = 'ok' if _tc() else 'skip'\n"
            "except Exception:\n"
            "    st['triton_conv1d'] = 'skip'\n"
            "print('[Accel]', st)\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    print(accel_chk.stdout.strip() or accel_chk.stderr[:200], flush=True)

    if any(p.lower() == "nltk" for p in merged_pkgs):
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

    if extra_setup_py.strip():
        subprocess.run([sys.executable, "-c", extra_setup_py.strip()], check=True)


def preflight_check_imports(proj_root: Path) -> list[str]:
    """Fail-fast AST import verification across all project `.py` files (including lazy function imports)."""
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    local: set[str] = set()
    py_files: list[Path] = []
    for fp in sorted(proj_root.rglob("*.py")):
        if any(p in ("__pycache__", ".git", "tests") for p in fp.relative_to(proj_root).parts):
            continue
        py_files.append(fp)
        local.add(fp.stem)
        if fp.parent != proj_root:
            local.add(fp.parent.name)

    req: set[str] = set()

    def _walk(node: ast.AST, in_try: bool) -> None:
        if isinstance(node, ast.Try):
            guard = any(
                h.type is None
                or (
                    isinstance(h.type, ast.Name)
                    and h.type.id in ("ImportError", "ModuleNotFoundError", "Exception", "BaseException")
                )
                or (
                    isinstance(h.type, ast.Tuple)
                    and any(
                        isinstance(e, ast.Name)
                        and e.id in ("ImportError", "ModuleNotFoundError", "Exception", "BaseException")
                        for e in h.type.elts
                    )
                )
                for h in node.handlers
            )
            for s in node.body:
                _walk(s, in_try or guard)
            for h in node.handlers:
                for s in h.body:
                    _walk(s, in_try)
            for s in node.orelse + node.finalbody:
                _walk(s, in_try)
            return
        if not in_try:
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if top and top not in stdlib and top not in local:
                        req.add(top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top and top not in stdlib and top not in local:
                    req.add(top)
        for c in ast.iter_child_nodes(node):
            _walk(c, in_try)

    for fp in py_files:
        try:
            _walk(ast.parse(fp.read_text(encoding="utf-8", errors="ignore")), False)
        except SyntaxError:
            pass

    req_sorted = sorted(req)
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.util as u, json, sys; "
            "req = json.loads(sys.argv[1]); "
            "print(json.dumps(sorted(m for m in req if u.find_spec(m) is None)))",
            json.dumps(req_sorted),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    missing = json.loads(chk.stdout.strip() or "[]")
    if missing:
        raise ModuleNotFoundError(f"[Preflight FAIL-FAST] Missing required packages before model load: {missing}")
    print(f"[Preflight OK] Verified {len(req_sorted)} required imports across {len(py_files)} files: {req_sorted}", flush=True)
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
) -> tuple[str, str, Path, dict[str, tuple[int, int]]]:
    """Match or create `RUN_ID` on Drive and restore checkpoints in parallel (up to 8 workers)."""
    runs_fid = drive.ensure_folder([project, "runs"])
    existing_runs = [
        f
        for f in drive.list_children(runs_fid, mime="application/vnd.google-apps.folder")
        if str(f["name"]).startswith(run_prefix)
    ]
    if existing_runs and not force_new_run:
        run_id = str(existing_runs[0]["name"])
        run_remote_fid = str(existing_runs[0]["id"])
        print(f"[Resume] Reusing latest Drive RUN_ID={run_id}", flush=True)
    else:
        run_id = run_prefix + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_remote_fid = drive.ensure_folder([project, "runs", run_id])
        print(f"[Resume] Created fresh RUN_ID={run_id}", flush=True)

    out_dir = work_root / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    uploaded_sig: dict[str, tuple[int, int]] = {}
    seen_names: set[str] = set()
    remote_files: list[dict[str, Any]] = []
    for rf in drive.list_children(run_remote_fid):
        if rf.get("mimeType") == "application/vnd.google-apps.folder":
            continue
        rname = str(rf["name"])
        if rname in seen_names:
            continue
        seen_names.add(rname)
        remote_files.append(rf)
        drive._file_id_cache.setdefault((run_remote_fid, rname), str(rf["id"]))

    skip_exts = tuple(str(x).lower() for x in skip_resume_exts)
    skip_names = set(str(x) for x in skip_resume_names)

    def _should_skip(rf: dict[str, Any]) -> bool:
        name = str(rf["name"])
        low = name.lower()
        if name == "run.log" or (name.startswith("vr_") and name.endswith(".log")):
            return True
        if name in skip_names or any(low.endswith(ext) for ext in skip_exts):
            return True
        dst = out_dir / name
        rsize = int(rf["size"]) if rf.get("size") is not None else None
        if dst.is_file() and rsize is not None:
            st = dst.stat()
            lsize = st.st_size
            # Never overwrite an up-to-date file OR a strictly larger local partial checkpoint!
            if lsize == rsize or (name.endswith(".partial.jsonl") and lsize > rsize):
                uploaded_sig[name] = (st.st_mtime_ns, st.st_size)
                return True
        return False

    to_download = [rf for rf in remote_files if not _should_skip(rf)]
    if to_download:
        t0 = time.perf_counter()
        res_n, res_bytes = 0, 0

        def _dl_one(rf: dict[str, Any]) -> tuple[str, os.stat_result]:
            dst = out_dir / str(rf["name"])
            drive.download_file(str(rf["id"]), dst)
            return str(rf["name"]), dst.stat()

        with ThreadPoolExecutor(max_workers=min(8, len(to_download))) as ex:
            futs = [ex.submit(_dl_one, rf) for rf in to_download]
            for f in as_completed(futs):
                rname, st = f.result()
                uploaded_sig[rname] = (st.st_mtime_ns, st.st_size)
                res_n += 1
                res_bytes += st.st_size
        print(
            f"[Resume] Restored {res_n} file(s) ({res_bytes / 1024:.1f} KiB) in {time.perf_counter() - t0:.1f}s "
            f"(parallel x8, skipped {len(remote_files) - len(to_download)} logs/up-to-date)",
            flush=True,
        )

    return run_id, run_remote_fid, out_dir, uploaded_sig


class DriveSyncThread:
    """Background incremental parallel uploader with silent ENOENT handling for finished `.partial.jsonl`."""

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
        cands: list[tuple[Path, str]] = []
        try:
            for p in self._out_dir.iterdir():
                if p.is_file() and (
                    p.suffix in (".json", ".jsonl", ".md", ".log") or p.name.endswith(".partial.jsonl")
                ):
                    cands.append((p, p.name))
        except FileNotFoundError:
            pass
        vr_state = self._out_dir / "_vr_state" / self._run_id
        if vr_state.is_dir():
            try:
                for fp in vr_state.iterdir():
                    if fp.is_file() and (
                        fp.name in ("perf_probe.md", "perf_ticket.json") or fp.suffix == ".log"
                    ):
                        cands.append((fp, f"vr_{fp.name}" if fp.suffix == ".log" else fp.name))
            except FileNotFoundError:
                pass

        dirty: list[tuple[Path, str, tuple[int, int]]] = []
        with self._lock:
            for fp, rname in cands:
                try:
                    st = fp.stat()
                except FileNotFoundError:
                    continue
                sig = (st.st_mtime_ns, st.st_size)
                if self._uploaded_sig.get(rname) != sig:
                    dirty.append((fp, rname, sig))
        if not dirty:
            return

        def _up_one(item: tuple[Path, str, tuple[int, int]]) -> None:
            fp, rname, sig = item
            try:
                self._drive.upload_or_update(self._run_remote_fid, fp, remote_name=rname)
                with self._lock:
                    self._uploaded_sig[rname] = sig
            except FileNotFoundError:
                return
            except Exception as exc:
                print(f"[DriveSync] warn uploading {rname}: {exc}", flush=True)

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
) -> int:
    """Execute the full managed Colab run lifecycle after the slim stub extracts the bundle."""
    _ = bundle_name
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
    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

    clean_gpu_orphans(reap_pat)
    inject_hf_token()

    drive = PureDriveV3(
        client_id=oauth["client_id"],
        client_secret=oauth["client_secret"],
        refresh_token=oauth["refresh_token"],
    )
    install_runtime_deps(
        work_root=wroot,
        drive=drive,
        project=proj,
        pip_pkgs=pip_pkgs,
        extra_setup_py=extra_setup_py,
    )
    preflight_check_imports(wroot / proj)

    run_id, run_remote_fid, out_dir, uploaded_sig = resume_from_drive(
        drive,
        project=proj,
        run_prefix=prefix,
        force_new_run=bool(force_new_run),
        work_root=wroot,
        skip_resume_exts=skip_resume_exts,
        skip_resume_names=skip_resume_names,
    )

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
    cmd = [
        sys.executable,
        "-u",
        str(wroot / entry_relpath),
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
    print(clip_console_line("[Launch] " + " ".join(cmd)), flush=True)

    user_stopped = False
    rc = -1
    proc: subprocess.Popen[str] | None = None
    try:
        with open(log_path, "a", encoding="utf-8") as logf:
            logf.write(f"\n===== RUN {run_id} START {datetime.now(timezone.utc).isoformat()} =====\n")
            logf.flush()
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
            rc = proc.wait()
            logf.write(f"===== RUN {run_id} END rc={rc} {datetime.now(timezone.utc).isoformat()} =====\n")
            logf.flush()
        if rc != 0:
            raise RuntimeError(f"{entry_relpath} exited with rc={rc}")
        return 0
    except KeyboardInterrupt:
        user_stopped = True
        print("\n[Colab] Interrupted by user — terminating entire worker process group cleanly...", flush=True)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        subprocess.run(["pkill", "-9", "-f", reap_pat], check=False)
        print("[Colab] Worker tree cleaned — flushing Drive uploads and KEEPING runtime alive.", flush=True)
        return 130
    finally:
        syncer.stop_and_flush()
        print(f"[Drive] Final sync complete -> gdrive:{proj}/runs/{run_id}", flush=True)
        if auto_unassign and not user_stopped:
            print("[Colab] Auto-unassigning runtime cleanly...", flush=True)
            try:
                from google.colab import runtime  # type: ignore[import-not-found]

                runtime.unassign()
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
