"""Auto-loaded sitecustomize hook for zero-touch velarun performance probing.

Prepended to `PYTHONPATH` by `velarun.scheduler.gpu.task_env` for child jobs.
Chains any pre-existing downstream `sitecustomize.py` first so system/Colab hooks are
never shadowed, then activates `velarun.profiler.autoprof` when `VR_AUTOPROF=1`.
"""
from __future__ import annotations

import importlib.util
import os
import sys


def _chain_other_sitecustomize() -> None:
    this_file = os.path.realpath(__file__)
    this_dir = os.path.dirname(this_file)
    for entry in list(sys.path):
        if not entry:
            continue
        try:
            real_entry = os.path.realpath(entry)
        except OSError:
            continue
        if real_entry == this_dir:
            continue
        cand = os.path.join(real_entry, "sitecustomize.py")
        if os.path.isfile(cand) and os.path.realpath(cand) != this_file:
            try:
                spec = importlib.util.spec_from_file_location("_vr_chained_sitecustomize", cand)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
            except Exception:
                pass
            break


def _activate_autoprof() -> None:
    flag = os.environ.get("VR_AUTOPROF", "0")
    if flag != "1":
        return
    out_p = os.environ.get("VR_AUTOPROF_OUT", "").strip()
    if not out_p:
        return
    autoprof_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
        "autoprof.py",
    )
    if not os.path.isfile(autoprof_path):
        return
    spec = importlib.util.spec_from_file_location("_vr_autoprof_runtime", autoprof_path)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_vr_autoprof_runtime"] = mod
    spec.loader.exec_module(mod)
    mod.install_from_env()


try:
    _chain_other_sitecustomize()
except Exception:
    pass

try:
    _activate_autoprof()
except Exception:
    pass

try:
    _owner_pid = os.environ.get("VR_AUTOPROF_OWNER_PID", "").strip()
    if (
        os.environ.get("VR_CLEAN_CONSOLE", "1").strip() != "0"
        and os.environ.get("VR_AUTOPROF") == "1"
        and (not _owner_pid or _owner_pid == str(os.getpid()))
    ):
        from velarun.logging.term import install_clean_console

        install_clean_console()
except Exception:
    pass
