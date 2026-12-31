"""Colab runtime environment provisioning, GPU floor guard, Triton cache sync, and AST preflight."""
from __future__ import annotations

import importlib
import importlib.metadata as importlib_metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from velarun.host.drive_v3 import PureDriveV3


def wrap_console_line(s: str, max_len: int = 140, *, indent: str = "  ") -> str:
    """Wrap long console line(s) onto indented continuation lines (ANSI-aware, zero truncation)."""
    from velarun.logging.runlog import wrap_line

    return wrap_line(s, max_len=max_len, indent=indent)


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

    Override with `VR_ALLOW_SUB_L4=1`, `VR_MIN_GPU_VRAM_GB=0`, or `VR_MIN_COMPUTE_CAP=0`.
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


def clean_gpu_orphans(reap_pattern: str, *, quiet: bool = False) -> tuple[str | None, dict[str, Any]]:
    """Kill leftover GPU worker processes safely and return `(sm_tag, gpu_info)` directly."""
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
    sm_tag: str | None = info.get("sm_tag")
    if out_s and not quiet:
        first_ln = out_s.splitlines()[0].strip()
        parts = [p.strip() for p in first_ln.split(",")]
        if len(parts) >= 4 and "." in parts[3]:
            _cprint(f"[GPU Clean Check] {', '.join(parts[:3])}")
        else:
            _cprint(f"[GPU Clean Check] {out_s}")
    return sm_tag, info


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
    """Return True iff `pkg_name` is genuinely installed in site-packages pointing into `expected_root`."""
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
    """Restore Drive-backed `TRITON_CACHE_DIR` from global `_shared_triton_cache/<env_tag>.tar.gz`."""
    _ = project
    try:
        tag = env_tag or _probe_triton_cache_env_tag(sm_tag_hint=sm_tag_hint)
        if not tag:
            return None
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
                    f"from _shared_triton_cache in {dt_tc:.1f}s -> {cache_dir}"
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
    _ = (project, work_root)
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
        if cur_files <= init_files:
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


def install_runtime_deps(
    *,
    work_root: Path,
    drive: PureDriveV3,
    project: str,
    pip_pkgs: Sequence[str],
    entry_relpath: str | Path | None = None,
    extra_setup_py: str = "",
    timer: _StartupTimer | None = None,
    discovered_imports: Sequence[str] | None = None,
    quiet: bool = False,
    accel_out: dict[str, str] | None = None,
) -> list[str]:
    """Install bundled editable `velarun`/`celeris` + required PyPI packages + zero-compile accelerators."""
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
                cached_imports = discover_required_imports(proj_dir, entry_relpath=entry_relpath)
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
    entry_relpath: str | Path | None = None,
    cached_imports: Sequence[str] | None = None,
    verbose: bool | None = None,
) -> list[str]:
    """Fail-fast AST import verification across reachable project `.py` files (zero-fork in-process find_spec).

    Follows the Dark Cockpit Principle: silent on healthy package lists (1-line summary), loud on
    missing packages or high-risk GPU/engine bypass overrides. Set `VR_VERBOSE_STARTUP=1` for full
    import lists and folded low-risk pragmas.
    """
    _refresh_editable_sys_path(proj_root.parent)
    if cached_imports:
        req_sorted = sorted(set(str(x) for x in cached_imports))
    else:
        from velarun.host.colab_cell import discover_required_imports

        req_sorted = discover_required_imports(proj_root, entry_relpath=entry_relpath)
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


__all__ = [
    "ColabGpuBelowFloorError",
    "_StartupTimer",
    "_check_triton_conv1d_ok",
    "_check_triton_mamba2_ok",
    "_cprint",
    "_has_resumed_result_files",
    "_is_editable_inside",
    "_is_pip_pkg_installed",
    "_parse_smi_gpu_line",
    "_probe_triton_cache_env_tag",
    "_reap_pattern_safe",
    "_refresh_editable_sys_path",
    "_restore_triton_cache",
    "_save_triton_cache",
    "_start_early_model_prefetch",
    "_try_fast_causal_conv1d_wheel",
    "check_min_gpu_spec",
    "clean_gpu_orphans",
    "inject_hf_token",
    "install_runtime_deps",
    "preflight_check_imports",
    "wrap_console_line",
]
