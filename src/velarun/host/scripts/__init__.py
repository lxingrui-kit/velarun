"""Bundled shell & Colab notebook templates for velarun projects."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

_DIR = Path(__file__).resolve().parent
SCRIPT_NAMES: tuple[str, ...] = (
    "run.sh",
    "bootstrap.sh",
    "colab_ctl.sh",
    "env_b2.sh",
    "colab_launch.ipynb",
)


def get_script_path(name: str) -> Path:
    """Return path to a bundled launcher template script."""
    if name not in SCRIPT_NAMES:
        raise KeyError(f"Unknown template script: {name!r} (available: {SCRIPT_NAMES})")
    return _DIR / name


def export_scripts(
    dest_dir: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> list[Path]:
    """Copy bundled shell/notebook templates into a project directory."""
    dst = Path(dest_dir)
    dst.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in SCRIPT_NAMES:
        src = get_script_path(name)
        target = dst / name
        if target.exists() and not overwrite:
            continue
        shutil.copyfile(src, target)
        if name.endswith(".sh"):
            try:
                os.chmod(target, 0o755)
            except OSError:
                pass
        written.append(target)
    return written
