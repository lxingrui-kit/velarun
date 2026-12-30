#!/usr/bin/env python3
"""Canonical, regression-proof Colab single-cell generator (`python -m velarun.host.colab_cell`).

Renders a slim (~75-line) Colab bootstrap cell that downloads/extracts the Drive bundle and
delegates all runtime orchestration (GPU orphan reaping, sub-L4 floor check, `HF_TOKEN`
injection, Drive v3 resume/sync, Triton cache sync, AST preflight, `killpg`, and auto-`unassign`)
to `velarun.host.colab_runner`.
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
    "av": "av",
    "bs4": "beautifulsoup4",
    "causal_conv1d": "causal-conv1d",
    "cv2": "opencv-python-headless",
    "dateutil": "python-dateutil",
    "decord": "decord",
    "diffusers": "diffusers",
    "dotenv": "python-dotenv",
    "einops": "einops",
    "encodec": "encodec",
    "faster_whisper": "faster-whisper",
    "fla": "flash-linear-attention",
    "ftfy": "ftfy",
    "git": "GitPython",
    "huggingface_hub": "huggingface_hub",
    "imageio": "imageio",
    "jiwer": "jiwer",
    "julius": "julius",
    "Levenshtein": "python-Levenshtein",
    "librosa": "librosa",
    "liger_kernel": "liger-kernel",
    "mamba_ssm": "mamba-ssm",
    "open_clip": "open-clip-torch",
    "pesq": "pesq",
    "phonemizer": "phonemizer",
    "PIL": "Pillow",
    "pkg_resources": "setuptools",
    "rouge_score": "rouge-score",
    "sklearn": "scikit-learn",
    "soundfile": "soundfile",
    "speechbrain": "speechbrain",
    "timm": "timm",
    "wavtokenizer": "wavtokenizer",
    "whisper": "openai-whisper",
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
    velarun_git_url: str = "git+https://github.com/lxingrui-kit/velarun.git",
) -> str:
    """Render the canonical slim Colab notebook launcher cell (~75 lines)."""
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
    seen: set[str] = set()
    pip_dedup: list[str] = []
    for pkg in pip_pkgs:
        if pkg not in seen:
            seen.add(pkg)
            pip_dedup.append(pkg)

    extra_args_list = [str(x) for x in extra_cli_args]
    skip_exts_tuple = tuple(str(x).lower() for x in skip_resume_exts)
    skip_names_tuple = tuple(str(x) for x in skip_resume_names)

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
        cfg_lines.append(f"    skip_resume_exts={skip_exts_tuple!r},")
    if skip_names_tuple:
        cfg_lines.append(f"    skip_resume_names={skip_names_tuple!r},")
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

_CELL_T0 = time.perf_counter()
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
    cell_t0=_CELL_T0,
)
'''


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the canonical slim Colab single-cell runner.")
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
    )
    if args.out:
        Path(args.out).write_text(cell, encoding="utf-8")
    else:
        sys.stdout.write(cell)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
