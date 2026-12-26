#!/usr/bin/env python3
"""Canonical, regression-proof Colab single-cell generator (`python -m velarun.host.colab_cell`).

Eliminates hand-written 200-line Colab boilerplate so hard-won invariants NEVER regress:
  1. Startup GPU orphan reaper (`pkill -9` + `nvidia-smi` clean VRAM verification).
  2. `start_new_session=True` + full process-group `os.killpg` on `KeyboardInterrupt` (zero GPU zombies on Stop; keeps runtime alive).
  3. Automatic `google.colab.runtime.unassign()` on normal finish OR unhandled exception.
  4. Safe Triton acceleration stack (`flash-linear-attention`, `liger-kernel`, `hf-transfer`) +
     `--only-binary=:all:` zero-compile try for `causal-conv1d` & `flashinfer-python` (never compiles `flash-attn` or installs `vllm`).
  5. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `HF_HUB_ENABLE_HF_TRANSFER=1`, `HF_TOKEN` from `google.colab.userdata`.
  6. Pure-Python `requests` Google Drive REST API v3 (zero `drive.mount`, zero `rclone` binary inside Colab).
  7. Automatic `RUN_ID` resume matching the latest Drive run folder and pulling back historical checkpoints.
  8. Background incremental Drive sync + final flush INCLUDING `_vr_state/<RUN_ID>/*.log`, `perf_probe.md`, `perf_ticket.json`.
  9. Top-of-cell `SUITES`, `MODEL_ID`, `FORCE_NEW_RUN` variables always visible at lines 1-6.
"""
from __future__ import annotations

import argparse
import ast
import configparser
import json
from pathlib import Path
import sys
from typing import Sequence

DEFAULT_RCLONE_CONF = r"C:\Users\Gionix\scoop\apps\rclone\current\rclone.conf"

# Common top-level import name -> PyPI package name mapping
_IMPORT_TO_PIP: dict[str, str] = {
    "absl": "absl-py",
    "antlr4": "antlr4-python3-runtime",
    "attr": "attrs",
    "bs4": "beautifulsoup4",
    "causal_conv1d": "causal-conv1d",
    "cv2": "opencv-python",
    "dateutil": "python-dateutil",
    "dotenv": "python-dotenv",
    "einops": "einops",
    "fla": "flash-linear-attention",
    "git": "GitPython",
    "huggingface_hub": "huggingface_hub",
    "Levenshtein": "python-Levenshtein",
    "liger_kernel": "liger-kernel",
    "mamba_ssm": "mamba-ssm",
    "PIL": "Pillow",
    "pkg_resources": "setuptools",
    "rouge_score": "rouge-score",
    "sklearn": "scikit-learn",
    "yaml": "PyYAML",
}

_BUILTIN_OR_PREINSTALLED = {
    "celeris",
    "google",
    "numpy",
    "packaging",
    "pandas",
    "pip",
    "pytest",
    "requests",
    "scipy",
    "setuptools",
    "torch",
    "torchaudio",
    "torchvision",
    "tqdm",
    "transformers",
    "triton",
    "velarun",
}


def discover_required_imports(project_dir: str | Path) -> list[str]:
    """AST-scan all `.py` files under `project_dir` for unconditional third-party top-level imports.

    Includes lazy imports inside functions/classes so hidden dependencies (like `colorama` inside a
    grader) are caught BEFORE launching a GPU job, while skipping imports guarded by `try/except`.
    """
    root = Path(project_dir)
    if not root.is_dir():
        return []
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    skip_dirs = {"__pycache__", ".git", ".pytest_cache", "build", "dist", "tests", "runs", "results"}
    py_files: list[Path] = []
    local_mods: set[str] = set()
    for fp in sorted(root.rglob("*.py")):
        rel_parts = fp.relative_to(root).parts
        if any(p in skip_dirs or p.startswith("_local_micro_check") or p.startswith("_colab") for p in rel_parts):
            continue
        py_files.append(fp)
        # Treat top-level modules/packages AND sibling modules inside vendored packages (e.g.
        # `iheval_eval/evaluation_main.py` imported via `sys.path.insert`) as local modules.
        if len(rel_parts) == 1:
            local_mods.add(fp.stem)
        else:
            top_dir = rel_parts[0]
            if (root / top_dir / "__init__.py").is_file() or top_dir in ("src",):
                local_mods.add(top_dir)
                if top_dir == "src" and len(rel_parts) >= 2:
                    local_mods.add(Path(rel_parts[1]).stem)
                if fp.stem != "__init__":
                    local_mods.add(fp.stem)
            elif (fp.parent / "__init__.py").is_file():
                local_mods.add(fp.parent.name)
                if fp.stem != "__init__":
                    local_mods.add(fp.stem)
            if fp.stem != "__init__" and fp.parent == root:
                local_mods.add(fp.stem)

    found: set[str] = set()

    def _walk(node: ast.AST, in_try_import: bool) -> None:
        if isinstance(node, ast.Try):
            catches_import = False
            for h in node.handlers:
                if h.type is None:
                    catches_import = True
                elif isinstance(h.type, ast.Name) and h.type.id in ("ImportError", "ModuleNotFoundError", "Exception", "BaseException"):
                    catches_import = True
                elif isinstance(h.type, ast.Tuple):
                    for elt in h.type.elts:
                        if isinstance(elt, ast.Name) and elt.id in ("ImportError", "ModuleNotFoundError", "Exception", "BaseException"):
                            catches_import = True
            for stmt in node.body:
                _walk(stmt, in_try_import or catches_import)
            for h in node.handlers:
                for stmt in h.body:
                    _walk(stmt, in_try_import)
            for stmt in node.orelse + node.finalbody:
                _walk(stmt, in_try_import)
            return
        if not in_try_import:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top and top not in stdlib and top not in local_mods:
                        found.add(top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top and top not in stdlib and top not in local_mods:
                    found.add(top)
        for child in ast.iter_child_nodes(node):
            _walk(child, in_try_import)

    for fp in py_files:
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        _walk(tree, False)
    return sorted(found)


def discover_required_pip_packages(project_dir: str | Path) -> list[str]:
    """Map discovered unconditional third-party imports under `project_dir` to PyPI package names."""
    pkgs: list[str] = []
    for mod in discover_required_imports(project_dir):
        if mod in _BUILTIN_OR_PREINSTALLED:
            continue
        pkgs.append(_IMPORT_TO_PIP.get(mod, mod))
    return sorted(set(pkgs))


def read_rclone_drive_oauth(conf_path: str | Path = DEFAULT_RCLONE_CONF, section: str = "gdrive") -> dict[str, str]:
    """Read OAuth client_id, client_secret, and refresh_token from local rclone.conf."""
    cp = configparser.ConfigParser()
    p = Path(conf_path)
    if not p.is_file():
        raise FileNotFoundError(f"rclone.conf not found at {p}")
    cp.read(p, encoding="utf-8")
    if section not in cp:
        raise KeyError(f"Section [{section}] not found in {p}")
    sec = cp[section]
    tok_raw = json.loads(sec["token"])
    return {
        "client_id": sec["client_id"].strip(),
        "client_secret": sec["client_secret"].strip(),
        "refresh_token": str(tok_raw["refresh_token"]).strip(),
    }


def render_colab_cell(
    *,
    project: str,
    bundle_name: str,
    entry_relpath: str,
    model_id: str,
    suites: str,
    run_prefix: str = "",
    force_new_run: bool = False,
    heartbeat_sec: int = 45,
    extra_pip: Sequence[str] = (),
    scan_dir: str | Path | None = None,
    extra_setup_py: str = "",
    extra_cli_args: Sequence[str] = (),
    oauth_client_id: str = "",
    oauth_client_secret: str = "",
    oauth_refresh_token: str = "",
    reap_pattern: str = "",
    skip_resume_exts: Sequence[str] = (".log", ".md", ".pt"),
    skip_resume_names: Sequence[str] = (),
    inline: bool = False,
    velarun_git_url: str = "git+https://github.com/lxingrui-kit/velarun.git",
) -> str:
    """Render the canonical, regression-proof Colab notebook cell.

    By default (`inline=False`), renders a ~50-line slim bootstrap cell that downloads/extracts
    the Drive bundle and delegates all runtime orchestration, GPU orphan reaping, Drive sync,
    AST preflight, and `killpg`/auto-`unassign` handling to `velarun.host.colab_runner`.
    Pass `inline=True` for a fully self-contained legacy single-cell script.
    """
    proj = project.strip()
    prefix = (run_prefix or f"{proj.lower()}-").strip()
    if not prefix.endswith("-"):
        prefix += "-"
    entry_stem = Path(entry_relpath).stem
    reap_pat = reap_pattern.strip() or f"probe_.*\\.py|{entry_stem}|vr-par"
    scanned_pip = discover_required_pip_packages(scan_dir) if scan_dir else []
    pip_pkgs = [
        "flash-linear-attention",
        "liger-kernel",
        "datasets",
        "huggingface_hub",
        *scanned_pip,
        *[str(x).strip() for x in extra_pip if str(x).strip()],
    ]
    # Deduplicate preserving order
    seen: set[str] = set()
    pip_dedup: list[str] = []
    for pkg in pip_pkgs:
        if pkg not in seen:
            seen.add(pkg)
            pip_dedup.append(pkg)

    extra_args_list = [str(x) for x in extra_cli_args]
    extra_args_literal = json.dumps(extra_args_list)
    skip_exts_tuple = tuple(str(x).lower() for x in skip_resume_exts)
    skip_names_tuple = tuple(str(x) for x in skip_resume_names)
    skip_exts_literal = repr(skip_exts_tuple)
    skip_names_literal = repr(skip_names_tuple)

    if not inline:
        cfg_lines = [
            f"    project={proj!r},",
            f"    bundle_name={bundle_name!r},",
            f"    entry_relpath={entry_relpath!r},",
            "    model_id=MODEL_ID,",
            "    suites=SUITES,",
            f"    run_prefix={prefix!r},",
            "    force_new_run=FORCE_NEW_RUN,",
            "    heartbeat_sec=HEARTBEAT_UPLOAD_SEC,",
            "    work_root=WORK_ROOT,",
            "    oauth=OAUTH,",
            f"    pip_pkgs={pip_dedup!r},",
        ]
        if extra_setup_py.strip():
            cfg_lines.append(f"    extra_setup_py={extra_setup_py.strip()!r},")
        if extra_args_list:
            cfg_lines.append(f"    extra_cli_args={extra_args_list!r},")
        if reap_pattern.strip():
            cfg_lines.append(f"    reap_pattern={reap_pat!r},")
        if skip_exts_tuple != (".log", ".md", ".pt"):
            cfg_lines.append(f"    skip_resume_exts={skip_exts_literal},")
        if skip_names_tuple:
            cfg_lines.append(f"    skip_resume_names={skip_names_literal},")
        cfg_body = "\n".join(cfg_lines)
        return f'''# ======================== 顶部可调参数 ========================
SUITES = {suites!r}
MODEL_ID = {model_id!r}
FORCE_NEW_RUN = {bool(force_new_run)!r}
HEARTBEAT_UPLOAD_SEC = {int(heartbeat_sec)}
# ============================================================

import importlib, inspect, os, random, subprocess, sys, tarfile, time
from pathlib import Path
import requests

os.environ.setdefault("USE_HUB_KERNELS", "0")
WORK_ROOT = Path("/content/{proj.lower()}_work")
WORK_ROOT.mkdir(parents=True, exist_ok=True)
OAUTH = {{
    "client_id": {oauth_client_id!r},
    "client_secret": {oauth_client_secret!r},
    "refresh_token": {oauth_refresh_token!r},
}}

def _req_retry(method: str, url: str, **kw):
    for att in range(5):
        try:
            r = requests.request(method, url, **kw)
            if r.status_code in (429, 500, 502, 503, 504) and att < 4:
                time.sleep(min(15.0, 0.5 * (2 ** att) + random.uniform(0.0, 0.25)))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException:
            if att < 4:
                time.sleep(min(15.0, 0.5 * (2 ** att) + random.uniform(0.0, 0.25)))
                continue
            raise
    raise RuntimeError(f"Drive request failed: {{method}} {{url}}")

def _safe_extract(tf: tarfile.TarFile, dst_dir: Path) -> None:
    if "filter" in inspect.signature(tf.extractall).parameters:
        tf.extractall(dst_dir, filter="data")
        return
    base = dst_dir.resolve()
    ms = [m for m in tf.getmembers() if not (m.issym() or m.islnk() or os.path.isabs(m.name)) and ((base / m.name).resolve() == base or base in (base / m.name).resolve().parents)]
    tf.extractall(dst_dir, members=ms)

def _fetch_bundle(proj: str, bname: str, dst: Path) -> None:
    rt = _req_retry("POST", "https://oauth2.googleapis.com/token", data={{**OAUTH, "grant_type": "refresh_token"}}, timeout=30)
    hdr = {{"Authorization": f"Bearer {{rt.json()['access_token']}}"}}
    def _find(pid: str, name: str, mime: str | None = None):
        esc = name.replace("'", "\\\\'")
        q = f"'{{pid}}' in parents and trashed = false and name = '{{esc}}'" + (f" and mimeType = '{{mime}}'" if mime else "")
        return _req_retry("GET", "https://www.googleapis.com/drive/v3/files", headers=hdr, params={{"q": q, "fields": "files(id)", "orderBy": "modifiedTime desc", "pageSize": 5}}, timeout=30).json().get("files", [])
    p = _find("root", proj, "application/vnd.google-apps.folder")
    b = _find(p[0]["id"], "_bundles", "application/vnd.google-apps.folder") if p else []
    hits = _find(b[0]["id"], bname) if b else []
    assert hits, f"Missing {{proj}}/_bundles/{{bname}} on Drive!"
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with _req_retry("GET", f"https://www.googleapis.com/drive/v3/files/{{hits[0]['id']}}?alt=media", headers=hdr, stream=True, timeout=120) as r:
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if chunk: f.write(chunk)
    os.replace(tmp, dst)
    with tarfile.open(dst, "r:gz") as tf:
        _safe_extract(tf, WORK_ROOT)
    print(f"[Drive] Downloaded & extracted {{bname}} ({{dst.stat().st_size/1024:.1f}} KiB)", flush=True)

_fetch_bundle({proj!r}, {bundle_name!r}, WORK_ROOT / {bundle_name!r})
_vr_src = str(WORK_ROOT / "velarun" / "src")
if os.path.isfile(WORK_ROOT / "velarun" / "src" / "velarun" / "host" / "colab_runner.py"):
    sys.path[:] = [_vr_src] + [p for p in sys.path if p != _vr_src]
else:
    sys.path[:] = [p for p in sys.path if p != _vr_src]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", {velarun_git_url!r}], check=True)
for _m in [k for k in sys.modules if k == "velarun" or k.startswith("velarun.")]:
    del sys.modules[_m]
importlib.invalidate_caches()
from velarun.host.colab_runner import run_colab_launcher
run_colab_launcher(
{cfg_body}
)
'''

    extra_setup_block = ""
    if extra_setup_py.strip():
        extra_setup_block = f"subprocess.run([sys.executable, '-c', {extra_setup_py.strip()!r}], check=True)\n"

    return f'''# ======================== 顶部可调参数 ========================
SUITES = {suites!r}
MODEL_ID = {model_id!r}
FORCE_NEW_RUN = {bool(force_new_run)!r}
HEARTBEAT_UPLOAD_SEC = {int(heartbeat_sec)}
# ============================================================

import importlib.util, json, os, random, re, signal, subprocess, sys, tarfile, threading, time
from datetime import datetime, timezone
from pathlib import Path
import requests

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

# 0) 启动前安全清理上次点停止可能残留的孤儿 GPU 进程（排除祖先链防自杀 + nvidia-smi 显存 PID 双保险）
def _ancestor_pids():
    seen, pid = set(), os.getpid()
    while pid and pid not in seen:
        seen.add(pid)
        try:
            with open(f"/proc/{{pid}}/stat", encoding="utf-8") as _f:
                pid = int(_f.read().rsplit(")", 1)[1].split()[1])
        except Exception:
            break
    return seen

def _reap_pattern_safe(pat_s):
    if not pat_s:
        return
    if os.path.isdir("/proc"):
        skip = _ancestor_pids()
        rx = re.compile(pat_s)
        for ent in os.listdir("/proc"):
            if not ent.isdigit():
                continue
            pid = int(ent)
            if pid <= 1 or pid in skip:
                continue
            try:
                raw = Path(f"/proc/{{pid}}/cmdline").read_bytes()
                cmd = " ".join(a.decode("utf-8", "replace") for a in raw.split(b"\\0") if a)
                if rx.search(cmd):
                    os.kill(pid, signal.SIGKILL)
            except OSError:
                continue
    else:
        subprocess.run(["pkill", "-9", "-f", pat_s], check=False)

_reap_pattern_safe({reap_pat!r})
_gpu_pids = subprocess.run(
    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
    capture_output=True, text=True, check=False,
).stdout.splitlines()
_skip_pids = _ancestor_pids()
for _line in _gpu_pids:
    _s = _line.strip()
    if _s.isdigit() and int(_s) not in _skip_pids:
        try:
            os.kill(int(_s), signal.SIGKILL)
        except OSError:
            pass
time.sleep(1.0)
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
print("[GPU Clean Check]", smi.stdout.strip(), flush=True)

# 1) 注入 HF_TOKEN（保持原生 hf_xet / hf_transfer 全速）
try:
    from google.colab import userdata
    hf_tok = userdata.get("HF_TOKEN")
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok.strip()
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_tok.strip()
        print("[HF] Injected HF_TOKEN from Colab Secrets.", flush=True)
except Exception as e:
    print(f"[HF] Note: HF_TOKEN secret not loaded ({{e}}); proceeding with public access.", flush=True)

# 2) 纯 Python Google Drive REST API v3 客户端（零弹窗直连）
OAUTH_CLIENT_ID = {oauth_client_id!r}
OAUTH_CLIENT_SECRET = {oauth_client_secret!r}
OAUTH_REFRESH_TOKEN = {oauth_refresh_token!r}

_RETRY_HTTP_CODES = {{429, 500, 502, 503, 504}}

class PureDriveV3:
    def __init__(self):
        self._lock = threading.Lock()
        self._key_locks_guard = threading.Lock()
        self._key_locks = {{}}
        self._token = None
        self._exp = 0.0
        self._folder_cache = {{}}
        self._file_id_cache = {{}}
        self._tls = threading.local()

    def _session(self):
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            self._tls.session = sess
        return sess

    def _key_lock(self, key):
        with self._key_locks_guard:
            lk = self._key_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._key_locks[key] = lk
            return lk

    def _headers(self):
        with self._lock:
            now = time.time()
            if not self._token or now > self._exp - 120:
                for attempt in range(5):
                    r = requests.post(
                        "https://oauth2.googleapis.com/token",
                        data={{
                            "client_id": OAUTH_CLIENT_ID,
                            "client_secret": OAUTH_CLIENT_SECRET,
                            "refresh_token": OAUTH_REFRESH_TOKEN,
                            "grant_type": "refresh_token",
                        }},
                        timeout=30,
                    )
                    if r.status_code in _RETRY_HTTP_CODES and attempt < 4:
                        time.sleep(min(15.0, 0.5 * (2 ** attempt) + random.uniform(0.0, 0.25)))
                        continue
                    r.raise_for_status()
                    d = r.json()
                    self._token = d["access_token"]
                    self._exp = time.time() + float(d.get("expires_in", 3600))
                    break
            return {{"Authorization": f"Bearer {{self._token}}"}}

    def _request_with_retry(self, method, url, *, headers=None, max_attempts=5, allow_404=False, **kwargs):
        sess = self._session()
        extra = dict(headers) if headers else {{}}
        data_obj = kwargs.get("data")
        for attempt in range(max_attempts):
            if attempt > 0 and data_obj is not None and hasattr(data_obj, "seek"):
                try:
                    data_obj.seek(0)
                except OSError:
                    pass
            try:
                r = sess.request(method, url, headers={{**self._headers(), **extra}}, **kwargs)
            except requests.RequestException:
                if attempt + 1 < max_attempts:
                    time.sleep(min(15.0, 0.5 * (2 ** attempt) + random.uniform(0.0, 0.25)))
                    continue
                raise
            if r.status_code == 401 and attempt + 1 < max_attempts:
                with self._lock:
                    self._token = None
                    self._exp = 0.0
                continue
            if r.status_code in _RETRY_HTTP_CODES and attempt + 1 < max_attempts:
                time.sleep(min(15.0, 0.5 * (2 ** attempt) + random.uniform(0.0, 0.25)))
                continue
            if allow_404 and r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        raise RuntimeError(f"Drive request failed: {{method}} {{url}}")

    def list_children(self, parent_id, *, name=None, mime=None):
        q = [f"'{{parent_id}}' in parents", "trashed = false"]
        if name is not None:
            esc = name.replace("'", "\\\\'")
            q.append(f"name = '{{esc}}'")
        if mime is not None:
            q.append(f"mimeType = '{{mime}}'")
        out, tok = [], None
        while True:
            params = {{
                "q": " and ".join(q),
                "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,size)",
                "orderBy": "modifiedTime desc",
                "pageSize": 500,
            }}
            if tok:
                params["pageToken"] = tok
            r = self._request_with_retry("GET", "https://www.googleapis.com/drive/v3/files", params=params, timeout=30)
            body = r.json()
            out.extend(body.get("files", []))
            tok = body.get("nextPageToken")
            if not tok:
                break
        return out

    def ensure_subpath(self, root_id, path_parts):
        cur = str(root_id)
        acc = (cur,)
        for part in path_parts:
            part = str(part)
            if not part or part == ".":
                continue
            acc = acc + (part,)
            with self._lock:
                cached = self._folder_cache.get(acc)
            if cached is not None:
                cur = cached
                continue
            with self._key_lock((cur, f"dir:{{part}}")):
                with self._lock:
                    cached = self._folder_cache.get(acc)
                if cached is not None:
                    cur = cached
                    continue
                hits = self.list_children(cur, name=part, mime="application/vnd.google-apps.folder")
                if hits:
                    cur = hits[0]["id"]
                else:
                    r = self._request_with_retry(
                        "POST",
                        "https://www.googleapis.com/drive/v3/files",
                        headers={{"Content-Type": "application/json"}},
                        json={{"name": part, "mimeType": "application/vnd.google-apps.folder", "parents": [cur]}},
                        timeout=30,
                    )
                    cur = r.json()["id"]
                with self._lock:
                    self._folder_cache[acc] = cur
        return cur

    def ensure_folder(self, path_parts):
        return self.ensure_subpath("root", path_parts)

    def download_file(self, file_id, dst_path: Path):
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        r = self._request_with_retry(
            "GET",
            f"https://www.googleapis.com/drive/v3/files/{{file_id}}?alt=media",
            stream=True,
            timeout=120,
        )
        tmp = dst_path.with_name(f"{{dst_path.name}}.{{threading.get_ident()}}.tmp")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
        os.replace(tmp, dst_path)

    def upload_or_update(self, parent_id, local_path: Path, remote_name=None):
        name = remote_name or local_path.name
        cache_key = (parent_id, name)
        def _patch(file_id):
            with open(local_path, "rb") as fh:
                return self._request_with_retry(
                    "PATCH",
                    f"https://www.googleapis.com/upload/drive/v3/files/{{file_id}}?uploadType=media",
                    headers={{"Content-Type": "application/octet-stream"}},
                    data=fh,
                    timeout=120,
                    allow_404=True,
                )
        with self._lock:
            fid = self._file_id_cache.get(cache_key)
        if fid is not None:
            r = _patch(fid)
            if r.status_code != 404:
                return fid
            with self._lock:
                self._file_id_cache.pop(cache_key, None)
        with self._key_lock(cache_key):
            with self._lock:
                fid = self._file_id_cache.get(cache_key)
            if fid is None:
                hits = self.list_children(parent_id, name=name)
                if hits:
                    fid = hits[0]["id"]
                    with self._lock:
                        self._file_id_cache[cache_key] = fid
            if fid is not None:
                r = _patch(fid)
                if r.status_code != 404:
                    return fid
                with self._lock:
                    self._file_id_cache.pop(cache_key, None)
            r_meta = self._request_with_retry(
                "POST",
                "https://www.googleapis.com/drive/v3/files",
                headers={{"Content-Type": "application/json"}},
                json={{"name": name, "parents": [parent_id]}},
                timeout=30,
            )
            fid = r_meta.json()["id"]
            try:
                r_up = _patch(fid)
                if r_up.status_code == 404:
                    raise RuntimeError(f"Drive file {{fid}} disappeared during media upload")
            except BaseException:
                with self._lock:
                    self._file_id_cache.pop(cache_key, None)
                try:
                    self._request_with_retry(
                        "DELETE",
                        f"https://www.googleapis.com/drive/v3/files/{{fid}}",
                        max_attempts=2,
                        allow_404=True,
                        timeout=15,
                    )
                except Exception:
                    pass
                raise
            with self._lock:
                self._file_id_cache[cache_key] = fid
            return fid

drive = PureDriveV3()
WORK_ROOT = Path("/content/{proj.lower()}_work")
WORK_ROOT.mkdir(parents=True, exist_ok=True)

# 3) 拉取并覆盖解压最新 bundle（含项目代码 + 精确版本 velarun & celeris）
bundles_fid = drive.ensure_folder([{proj!r}, "_bundles"])
b_hits = drive.list_children(bundles_fid, name={bundle_name!r})
assert b_hits, "Missing {proj}/_bundles/{bundle_name} on Drive!"
tgz_path = WORK_ROOT / {bundle_name!r}
drive.download_file(b_hits[0]["id"], tgz_path)
import inspect as _inspect_tar
with tarfile.open(tgz_path, "r:gz") as tf:
    if "filter" in _inspect_tar.signature(tf.extractall).parameters:
        tf.extractall(WORK_ROOT, filter="data")
    else:
        _tb = WORK_ROOT.resolve()
        _tms = [m for m in tf.getmembers() if not (m.issym() or m.islnk() or os.path.isabs(m.name)) and ((_tb / m.name).resolve() == _tb or _tb in (_tb / m.name).resolve().parents)]
        tf.extractall(WORK_ROOT, members=_tms)
print(f"[Drive] Downloaded & extracted {bundle_name} ({{tgz_path.stat().st_size/1024:.1f}} KiB)", flush=True)

# 4) 安装 velarun + celeris + 纯 Triton 安全加速全家桶（零源码编译）
if (WORK_ROOT / "velarun").is_dir() and (WORK_ROOT / "celeris").is_dir():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-build-isolation",
         "-e", str(WORK_ROOT / "velarun"), "-e", str(WORK_ROOT / "celeris")],
        check=True,
    )
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{json.dumps(pip_dedup)}], check=True)
# C++ 扩展仅以零编译二进制轮子尝试（子进程探测 torch ABI 省 ~600MB 宿主机内存）
def _try_fast_causal_conv1d_wheel():
    if importlib.util.find_spec("causal_conv1d") is not None:
        return
    try:
        _probe = subprocess.run(
            [
                sys.executable, "-c",
                "import json, platform, sys, torch; "
                "ok = bool(torch.cuda.is_available() and getattr(torch.version, 'cuda', None)); "
                "print('null' if not ok else json.dumps({{"
                "'py_tag': f'cp{{sys.version_info.major}}{{sys.version_info.minor}}', "
                "'cu_major': str(torch.version.cuda).split('.')[0], "
                "'torch_mm': '.'.join(str(torch.__version__).split('+')[0].split('.')[:2]), "
                "'cxx11_abi': bool(getattr(torch._C, '_GLIBCXX_USE_CXX11_ABI', True)), "
                "'cap_maj': torch.cuda.get_device_capability(0)[0], "
                "'cap_min': torch.cuda.get_device_capability(0)[1], "
                "'arch': f'linux_{{platform.machine()}}'}}))",
            ],
            capture_output=True, text=True, timeout=60, check=False,
        )
        _lines = [ln.strip() for ln in (_probe.stdout or "").splitlines() if ln.strip()]
        _abi = json.loads(_lines[-1]) if _lines else None
        if not isinstance(_abi, dict):
            return
        py_tag = _abi["py_tag"]
        cu_major = _abi["cu_major"]
        torch_mm = _abi["torch_mm"]
        cxx11_abi = bool(_abi["cxx11_abi"])
        abi_tag = "abi1" if cxx11_abi else "abi0"
        cap_maj, cap_min = int(_abi["cap_maj"]), int(_abi["cap_min"])
        arch = _abi["arch"]
        env_tag = f"{{py_tag}}_cu{{cu_major}}_torch{{torch_mm}}_{{abi_tag}}_sm{{cap_maj}}{{cap_min}}_{{arch}}"
        # 1) Drive _wheels/<env_tag>/ cache (~1.5s)
        try:
            wfid = drive.ensure_folder([{proj!r}, "_wheels", env_tag])
            whls = [f for f in drive.list_children(wfid) if f["name"].endswith(".whl") and "causal_conv1d" in f["name"]]
            if whls:
                dst_w = WORK_ROOT / "_wheel_cache" / whls[0]["name"]
                drive.download_file(whls[0]["id"], dst_w)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", str(dst_w)], check=False)
                if importlib.util.find_spec("causal_conv1d") is not None:
                    return
        except Exception:
            pass
        # 2) Official GitHub Release ABI-exact prebuilt wheel (~3s)
        try:
            abi_tok = "cxx11abiTRUE" if cxx11_abi else "cxx11abiFALSE"
            want = (f"+cu{{cu_major}}torch{{torch_mm}}{{abi_tok}}", f"-{{py_tag}}-{{py_tag}}-{{arch}}.whl")
            r = requests.get("https://api.github.com/repos/Dao-AILab/causal-conv1d/releases/latest", timeout=15)
            if r.ok:
                for a in r.json().get("assets", []):
                    nm, url = str(a.get("name") or ""), str(a.get("browser_download_url") or "")
                    if url and all(tok in nm for tok in want):
                        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", url], check=False)
                        if importlib.util.find_spec("causal_conv1d") is not None:
                            return
        except Exception:
            pass
    except Exception:
        pass

_try_fast_causal_conv1d_wheel()
for _bin_pkg in ("causal-conv1d", "flashinfer-python"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", _bin_pkg], check=False)
accel_chk = subprocess.run(
    [sys.executable, "-c",
     "import importlib.util as u; "
     "st = {{k: ('ok' if u.find_spec(k) else 'skip') for k in ('fla', 'liger_kernel', 'causal_conv1d', 'mamba_ssm', 'flashinfer')}}; "
     "try:\\n    from celeris.triton_conv1d import triton_causal_conv1d_available as _tc; st['triton_conv1d'] = 'ok' if _tc() else 'skip'\\nexcept Exception:\\n    st['triton_conv1d'] = 'skip'\\n"
     "try:\\n    from celeris.triton_mamba2_chunk import triton_mamba2_chunk_scan_available as _tm; st['triton_mamba2'] = 'ok' if _tm() else 'skip'\\nexcept Exception:\\n    st['triton_mamba2'] = 'skip'\\n"
     "print('[Accel]', st)"],
    capture_output=True, text=True,
)
print(accel_chk.stdout.strip() or accel_chk.stderr[:200], flush=True)
{extra_setup_block}
# 4.5) Fail-Fast 启动前全仓 AST 静态依赖体检（含函数内懒加载 import，加载大模型前 1 秒揪出缺包！）
def _preflight_check_imports(proj_root: Path):
    import ast as _ast
    _stdlib = set(getattr(sys, "stdlib_module_names", ()))
    _local = set()
    _py_files = []
    for _fp in sorted(proj_root.rglob("*.py")):
        if any(p in ("__pycache__", ".git", "tests") for p in _fp.relative_to(proj_root).parts):
            continue
        _py_files.append(_fp)
        _local.add(_fp.stem)
        if _fp.parent != proj_root:
            _local.add(_fp.parent.name)
    _req = set()
    def _walk(_n, _in_try):
        if isinstance(_n, _ast.Try):
            _guard = any(
                h.type is None
                or (isinstance(h.type, _ast.Name) and h.type.id in ("ImportError", "ModuleNotFoundError", "Exception", "BaseException"))
                or (isinstance(h.type, _ast.Tuple) and any(isinstance(e, _ast.Name) and e.id in ("ImportError", "ModuleNotFoundError", "Exception", "BaseException") for e in h.type.elts))
                for h in _n.handlers
            )
            for _s in _n.body:
                _walk(_s, _in_try or _guard)
            for _h in _n.handlers:
                for _s in _h.body:
                    _walk(_s, _in_try)
            for _s in _n.orelse + _n.finalbody:
                _walk(_s, _in_try)
            return
        if not _in_try:
            if isinstance(_n, _ast.Import):
                for _a in _n.names:
                    _top = _a.name.split(".")[0]
                    if _top and _top not in _stdlib and _top not in _local:
                        _req.add(_top)
            elif isinstance(_n, _ast.ImportFrom) and _n.level == 0 and _n.module:
                _top = _n.module.split(".")[0]
                if _top and _top not in _stdlib and _top not in _local:
                    _req.add(_top)
        for _c in _ast.iter_child_nodes(_n):
            _walk(_c, _in_try)
    for _fp in _py_files:
        try:
            _walk(_ast.parse(_fp.read_text(encoding="utf-8", errors="ignore")), False)
        except SyntaxError:
            pass
    _chk = subprocess.run(
        [
            sys.executable, "-c",
            "import importlib.util as u, json, sys; "
            "req = json.loads(sys.argv[1]); "
            "print(json.dumps(sorted(m for m in req if u.find_spec(m) is None)))",
            json.dumps(sorted(_req)),
        ],
        capture_output=True, text=True, check=True,
    )
    _missing = json.loads(_chk.stdout.strip() or "[]")
    if _missing:
        raise ModuleNotFoundError(f"[Preflight FAIL-FAST] Missing required packages before model load: {{_missing}}")
    print(f"[Preflight OK] Verified {{len(_req)}} required imports across {{len(_py_files)}} files: {{sorted(_req)}}", flush=True)

_preflight_check_imports(WORK_ROOT / {proj!r})

# 5) RUN_ID 自动续跑匹配（反向拉回 Drive 最新同名目录产物）
runs_fid = drive.ensure_folder([{proj!r}, "runs"])
existing_runs = [
    f for f in drive.list_children(runs_fid, mime="application/vnd.google-apps.folder")
    if f["name"].startswith({prefix!r})
]
if existing_runs and not FORCE_NEW_RUN:
    RUN_ID = existing_runs[0]["name"]
    run_remote_fid = existing_runs[0]["id"]
    print(f"[Resume] Reusing latest Drive RUN_ID={{RUN_ID}}", flush=True)
else:
    RUN_ID = {prefix!r} + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_remote_fid = drive.ensure_folder([{proj!r}, "runs", RUN_ID])
    print(f"[Resume] Created fresh RUN_ID={{RUN_ID}}", flush=True)

OUT_DIR = WORK_ROOT / "runs" / RUN_ID
OUT_DIR.mkdir(parents=True, exist_ok=True)
_uploaded_sig = {{}}
_seen_remote_rels = set()
_remote_files = []
def _walk_remote_dir(_fid, _parts):
    _sub_seen = set()
    for rf in drive.list_children(_fid):
        rname = rf["name"]
        if rname in _sub_seen:
            continue
        _sub_seen.add(rname)
        if rf["mimeType"] == "application/vnd.google-apps.folder":
            _sp = _parts + (rname,)
            with drive._lock:
                drive._folder_cache.setdefault((run_remote_fid, *_sp), rf["id"])
            _walk_remote_dir(rf["id"], _sp)
            continue
        rel_p = "/".join((*_parts, rname)) if _parts else rname
        if rel_p in _seen_remote_rels:
            continue
        _seen_remote_rels.add(rel_p)
        _remote_files.append((rel_p, rf))
        drive._file_id_cache.setdefault((_fid, rname), rf["id"])

_walk_remote_dir(run_remote_fid, ())

_SKIP_RESUME_EXTS = {skip_exts_literal}
_SKIP_RESUME_NAMES = set({skip_names_literal})

def _should_skip_resume_file(rel_p, rf):
    name = rf["name"]
    low = name.lower()
    if name == "run.log" or (name.startswith("vr_") and name.endswith(".log")):
        return True
    if name in _SKIP_RESUME_NAMES or rel_p in _SKIP_RESUME_NAMES or any(low.endswith(ext) for ext in _SKIP_RESUME_EXTS):
        return True
    dst = OUT_DIR / rel_p
    rsize = int(rf["size"]) if rf.get("size") is not None else None
    if dst.is_file() and rsize is not None:
        st = dst.stat()
        lsize = st.st_size
        if lsize == rsize:
            _uploaded_sig[rel_p] = (st.st_mtime_ns, st.st_size)
            return True
        # Never overwrite a strictly larger local partial checkpoint OR larger/newer local .json/.jsonl!
        if name.endswith(".partial.jsonl") and lsize > rsize:
            return True
        if name.endswith((".json", ".jsonl")):
            _rmts = None
            try:
                _raw_mt = str(rf.get("modifiedTime") or "").strip()
                if _raw_mt:
                    _rmts = datetime.fromisoformat(_raw_mt[:-1] + "+00:00" if _raw_mt.endswith("Z") else _raw_mt).timestamp()
            except Exception:
                _rmts = None
            if lsize > rsize or (_rmts is not None and st.st_mtime > _rmts + 1.0):
                return True
    return False

_to_download = [(rel_p, rf) for rel_p, rf in _remote_files if not _should_skip_resume_file(rel_p, rf)]
if _to_download:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    _t_res0 = time.perf_counter()
    _res_n, _res_bytes = 0, 0
    def _dl_one(entry):
        rel_p, rf = entry
        dst = OUT_DIR / rel_p
        drive.download_file(rf["id"], dst)
        st = dst.stat()
        return rel_p, st
    with ThreadPoolExecutor(max_workers=min(8, len(_to_download))) as _ex:
        _futs = [_ex.submit(_dl_one, entry) for entry in _to_download]
        for _f in as_completed(_futs):
            _rname, _st = _f.result()
            _uploaded_sig[_rname] = (_st.st_mtime_ns, _st.st_size)
            _res_n += 1
            _res_bytes += _st.st_size
    print(
        f"[Resume] Restored {{_res_n}} file(s) ({{_res_bytes/1024:.1f}} KiB) in {{time.perf_counter()-_t_res0:.1f}}s "
        f"(parallel x8, recursive, skipped {{len(_remote_files)-len(_to_download)}} logs/up-to-date)",
        flush=True,
    )

# 6) 后台递归增量并行上传线程（含子目录产物 / *.partial.jsonl / *.json / *.md / run.log / _vr_state/*.log）
_stop_sync = threading.Event()
_sync_lock = threading.Lock()

def _sync_once():
    from concurrent.futures import ThreadPoolExecutor as _TPE, as_completed as _as_comp
    cands = []
    _skip_dirs = {{"__pycache__", ".git", ".tmp", "_vr_state"}}
    for p in OUT_DIR.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(OUT_DIR)
        parts = rel.parts
        if any(pt in _skip_dirs or pt.endswith(".tmp") for pt in parts[:-1]) or p.name.endswith(".tmp") or ".tmp." in p.name:
            continue
        if p.suffix in (".json", ".jsonl", ".md", ".log") or p.name.endswith(".partial.jsonl"):
            cands.append((p, rel.as_posix(), parts[:-1], p.name))
    vr_state = OUT_DIR / "_vr_state" / RUN_ID
    if vr_state.is_dir():
        for fp in vr_state.iterdir():
            if fp.is_file() and (fp.name in ("perf_probe.md", "perf_ticket.json") or fp.suffix == ".log"):
                _rn = f"vr_{{fp.name}}" if fp.suffix == ".log" else fp.name
                cands.append((fp, _rn, (), _rn))
    dirty = []
    with _sync_lock:
        for fp, sig_key, parent_parts, rname in cands:
            try:
                st = fp.stat()
            except FileNotFoundError:
                continue
            sig = (st.st_mtime_ns, st.st_size)
            if _uploaded_sig.get(sig_key) != sig:
                dirty.append((fp, sig_key, parent_parts, rname, sig))
    if not dirty:
        return
    def _up_one(item):
        fp, sig_key, parent_parts, rname, sig = item
        try:
            pfid = drive.ensure_subpath(run_remote_fid, parent_parts) if parent_parts else run_remote_fid
            drive.upload_or_update(pfid, fp, remote_name=rname)
            with _sync_lock:
                _uploaded_sig[sig_key] = sig
        except FileNotFoundError:
            # Benign race: worker cleaned up a finished .partial.jsonl between rglob() and open()
            return
        except Exception as exc:
            print(f"[DriveSync] warn uploading {{sig_key}}: {{exc}}", flush=True)
    with _TPE(max_workers=min(6, len(dirty))) as _ex:
        for _f in _as_comp([_ex.submit(_up_one, it) for it in dirty]):
            _f.result()

def _sync_loop():
    while not _stop_sync.wait(HEARTBEAT_UPLOAD_SEC):
        _sync_once()

sync_thr = threading.Thread(target=_sync_loop, daemon=True)
sync_thr.start()

# 7) 启动 velarun.Scheduler 主入口（独立进程组：点停止立刻 killpg 清理整棵子进程树且不 unassign；完成/异常自动 unassign）
import re as _re_clip
_ANSI_CLIP_RE = _re_clip.compile(r"\\x1b\\[[0-9;]*m")
def _clip_console_line(s: str, max_len: int = 140) -> str:
    nl = s.endswith("\\n")
    body = s.rstrip("\\r\\n")
    if len(_ANSI_CLIP_RE.sub("", body)) <= max_len:
        return s
    budget = max_len - 3
    out, vis, saw_ansi, pos = [], 0, False, 0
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
    return "".join(out) + "..." + ("\\x1b[0m" if saw_ansi else "") + ("\\n" if nl else "")

LOG_PATH = OUT_DIR / "run.log"
cmd = [
    sys.executable, "-u", str(WORK_ROOT / {entry_relpath!r}),
    "--model-id", MODEL_ID,
    "--out-dir", str(OUT_DIR),
    "--run-id", RUN_ID,
    "--suites", SUITES,
    *{extra_args_literal},
]
print(_clip_console_line("[Launch] " + " ".join(cmd)), flush=True)

user_stopped = False
rc = -1
proc = None
try:
    with open(LOG_PATH, "a", encoding="utf-8") as logf:
        logf.write(f"\\n===== RUN {{RUN_ID}} START {{datetime.now(timezone.utc).isoformat()}} =====\\n")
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
            sys.stdout.write(_clip_console_line(line))
            sys.stdout.flush()
            logf.write(line)
            logf.flush()
        rc = proc.wait()
        logf.write(f"===== RUN {{RUN_ID}} END rc={{rc}} {{datetime.now(timezone.utc).isoformat()}} =====\\n")
        logf.flush()
    if rc != 0:
        raise RuntimeError(f"{entry_relpath} exited with rc={{rc}}")
except KeyboardInterrupt:
    user_stopped = True
    print("\\n[Colab] Interrupted by user — terminating entire worker process group cleanly...", flush=True)
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    _reap_pattern_safe({reap_pat!r})
    print("[Colab] Worker tree cleaned — flushing Drive uploads and KEEPING runtime alive.", flush=True)
finally:
    _stop_sync.set()
    sync_thr.join(timeout=5.0)
    _sync_once()
    print(f"[Drive] Final sync complete -> gdrive:{proj}/runs/{{RUN_ID}}", flush=True)
    if not user_stopped:
        print("[Colab] Auto-unassigning runtime cleanly...", flush=True)
        try:
            from velarun.host.colab_watchdog import call_colab_runtime_unassign
            _ok_u, _note_u = call_colab_runtime_unassign()
            if not _ok_u:
                from google.colab import runtime
                runtime.unassign()
        except Exception as e:
            print(f"[Colab] unassign skipped: {{e}}", flush=True)
'''


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the canonical regression-proof Colab single-cell runner.")
    ap.add_argument("--project", required=True)
    ap.add_argument("--bundle-name", required=True)
    ap.add_argument("--entry", required=True, help="Relative path inside WORK_ROOT, e.g. IFDriftProbe/run_ifdrift.py")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--suites", required=True)
    ap.add_argument("--run-prefix", default="")
    ap.add_argument("--force-new-run", action="store_true")
    ap.add_argument("--heartbeat-sec", type=int, default=45)
    ap.add_argument("--extra-pip", nargs="*", default=[])
    ap.add_argument("--scan-dir", default="", help="Auto-scan project dir AST for required third-party pip packages")
    ap.add_argument("--extra-setup-py", default="")
    ap.add_argument("--rclone-conf", default=DEFAULT_RCLONE_CONF)
    ap.add_argument("--inline", action="store_true", help="Emit legacy self-contained single-cell script instead of slim stub")
    ap.add_argument("--out", default="", help="Optional output file path (prints to stdout if omitted)")
    args = ap.parse_args(argv)

    oauth = read_rclone_drive_oauth(args.rclone_conf)
    cell = render_colab_cell(
        project=args.project,
        bundle_name=args.bundle_name,
        entry_relpath=args.entry,
        model_id=args.model_id,
        suites=args.suites,
        run_prefix=args.run_prefix,
        force_new_run=args.force_new_run,
        heartbeat_sec=args.heartbeat_sec,
        extra_pip=args.extra_pip,
        scan_dir=args.scan_dir or None,
        extra_setup_py=args.extra_setup_py,
        oauth_client_id=oauth["client_id"],
        oauth_client_secret=oauth["client_secret"],
        oauth_refresh_token=oauth["refresh_token"],
        inline=bool(args.inline),
    )
    if args.out:
        Path(args.out).write_text(cell, encoding="utf-8")
    else:
        sys.stdout.write(cell)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
