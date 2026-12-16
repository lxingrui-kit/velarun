#!/usr/bin/env python3
"""Automatic instance shutdown for RunPod, Vast.ai, and Google Colab Pro+.

Vast.ai tries: custom stop command -> `vastai destroy|stop instance <id> --yes` -> Vast REST API fallback.
RunPod tries: custom stop command -> `runpodctl stop pod` -> `runpodctl pod stop` -> GraphQL podStop.
Colab tries: watchdog marker delegation -> `google.colab.runtime.unassign()` -> TBE HTTP `/unassign`.
All shutdown paths swallow notification errors so cleanup never hangs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

from velarun.host.detector import is_colab, is_vast, vast_instance_id
from velarun.notify import feishu as notify


def _run_id() -> str:
    return (
        os.environ.get("VR_RUN_ID", "").strip()
        or "run-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    )


def _log_dir(workdir: str | None = None) -> str:
    root = os.path.abspath(workdir or os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
    state = os.environ.get("VR_STATE_DIR") or os.path.join(root, "logs", "runner")
    return os.path.join(state, _run_id())


def olog(msg: str, log_dir: str | None = None) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    d = log_dir or _log_dir()
    try:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "pod.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def notify_send(text: str, title: str | None = None) -> None:
    try:
        notify.send(text, title=title)
    except Exception as exc:
        olog(f"notify error: {type(exc).__name__}: {exc}")


def stop_cmds(pod_id: str) -> list[str]:
    """Candidate RunPod stop commands ordered by reliability."""
    override = os.environ.get("VR_STOP_CMD", "").strip()
    if override:
        return [override.format(pod=pod_id, instance=pod_id)]
    return [f"runpodctl stop pod {pod_id}", f"runpodctl pod stop {pod_id}"]


def vast_action() -> str:
    """Return Vast.ai shutdown action: 'destroy' (default, stops storage billing) or 'stop'."""
    raw = (
        os.environ.get("VR_VAST_SHUTDOWN_ACTION", "").strip()
        or os.environ.get("VR_VAST_ACTION", "").strip()
        or "destroy"
    ).lower()
    return "stop" if raw == "stop" else "destroy"


def vast_api_key() -> str:
    """Resolve Vast.ai API key from env or standard key files on the container."""
    for env_key in ("VR_VAST_API_KEY", "VAST_API_KEY", "CONTAINER_API_KEY"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    for path in (
        "/etc/vast_api_key",
        os.path.expanduser("~/.config/vastai/vast_api_key"),
        os.path.expanduser("~/.vast_api_key"),
    ):
        try:
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as fh:
                    val = fh.read().strip()
                if val:
                    return val
        except OSError:
            continue
    return ""


def vast_stop_cmds(inst_id: str, action: str | None = None, *, api_key: str | None = None) -> list[str]:
    """Candidate Vast.ai CLI shutdown commands ordered by reliability."""
    override = os.environ.get("VR_STOP_CMD", "").strip()
    if override:
        return [override.format(pod=inst_id, instance=inst_id)]
    act = action or vast_action()
    key = vast_api_key() if api_key is None else str(api_key or "").strip()
    q_id = shlex.quote(str(inst_id))
    key_flag = f" --api-key {shlex.quote(key)}" if key else ""
    if act == "stop":
        return [
            f"vastai stop instance {q_id}{key_flag}",
            f"python3 -m vastai stop instance {q_id}{key_flag}",
        ]
    return [
        f"vastai destroy instance {q_id} --yes{key_flag}",
        f"vastai destroy instance {q_id}{key_flag}",
        f"python3 -m vastai destroy instance {q_id} --yes{key_flag}",
    ]


_BOGUS_HINTS = (
    "unknown command",
    "unrecognized",
    "no such command",
    "flag provided but not defined",
    "invalid command",
    "usage:",
    "error:",
    "failed:",
    "unauthorized",
    "forbidden",
    "aborted",
    "401",
    "403",
    "404",
)


def _looks_bogus(text: str) -> bool:
    t = (text or "").lower()
    return any(h in t for h in _BOGUS_HINTS)


def _stop_via_api(pod_id: str) -> bool:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        return False
    body = json.dumps({"query": 'mutation{podStop(input:{podId:"%s"})}' % pod_id})
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={key}",
        data=body.encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = r.read().decode("utf-8", "replace")
        payload = json.loads(resp) if resp.strip() else {}
        if payload.get("errors"):
            olog(f"[shutdown] RunPod GraphQL fallback returned errors: {str(payload['errors'])[:200]}")
            return False
        olog("[shutdown] RunPod GraphQL podStop fallback succeeded")
        return True
    except Exception as exc:
        olog(f"[shutdown] RunPod GraphQL fallback failed: {type(exc).__name__}: {exc}")
        return False


def _stop_vast_via_api(inst_id: str, action: str | None = None) -> bool:
    """Directly invoke Vast.ai REST API to destroy (`DELETE`) or stop (`PUT`) an instance."""
    key = vast_api_key()
    if not key or not inst_id:
        return False
    act = action or vast_action()
    base = f"https://console.vast.ai/api/v0/instances/{inst_id}/"
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    if act == "stop":
        req = urllib.request.Request(
            base,
            data=json.dumps({"state": "stopped"}).encode("utf-8"),
            method="PUT",
            headers=headers,
        )
    else:
        req = urllib.request.Request(base, method="DELETE", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            status = int(getattr(r, "status", 200))
            resp = r.read().decode("utf-8", "replace")
        if 200 <= status < 300:
            try:
                payload = json.loads(resp) if resp.strip() else {}
            except ValueError:
                payload = {}
            if isinstance(payload, dict) and (payload.get("success") is False or payload.get("error")):
                olog(f"[shutdown] Vast REST API {act} rejected: {resp[:240]}")
                return False
            olog(f"[shutdown] Vast REST API {act} instance {inst_id} succeeded (HTTP {status})")
            return True
        olog(f"[shutdown] Vast REST API {act} returned HTTP {status}: {resp[:200]}")
        return False
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")[:240]
        except Exception:
            pass
        olog(f"[shutdown] Vast REST API {act} HTTP {exc.code}: {body or exc}")
        return False
    except Exception as exc:
        olog(f"[shutdown] Vast REST API {act} failed: {type(exc).__name__}: {exc}")
        return False


def _stop_vast() -> bool:
    """Terminate/stop a Vast.ai container via CLI with REST API fallback."""
    inst_id = vast_instance_id()
    act = vast_action()
    proj = os.environ.get("VR_PROJECT_NAME", "velarun")
    if not inst_id:
        olog("[shutdown] Vast.ai instance ID not set (CONTAINER_ID / VAST_CONTAINERLABEL / VAST_INSTANCE_ID)")
        notify_send(
            "Vast.ai instance ID missing (CONTAINER_ID / VAST_CONTAINERLABEL / VAST_INSTANCE_ID); "
            "automatic destroy could not be issued and instance may still bill.",
            title=f"{proj} {_run_id()} shutdown failed",
        )
        return False

    has_override = bool(os.environ.get("VR_STOP_CMD", "").strip())
    cmds = vast_stop_cmds(inst_id, action=act)
    last = ""
    if has_override or shutil.which("vastai"):
        for attempt in (1, 2, 3):
            cmd = cmds[min(attempt - 1, len(cmds) - 1)]
            redacted = cmd
            key = vast_api_key()
            if key:
                redacted = redacted.replace(key, "***")
            try:
                r = subprocess.run(
                    cmd,
                    shell=True,
                    input="y\n",
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                out = ((r.stdout or "") + (r.stderr or "")).strip()
                if key:
                    out = out.replace(key, "***")
                last = out[-300:]
                if r.returncode == 0 and not _looks_bogus(out):
                    olog(f"[shutdown] `{redacted}` issued (attempt {attempt}); Vast instance {inst_id} terminating")
                    return True
                olog(f"[shutdown] Vast attempt {attempt} failed rc={r.returncode}: {last}")
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
                olog(f"[shutdown] Vast attempt {attempt} exception: {last}")
            time.sleep(5)
    else:
        olog("[shutdown] `vastai` CLI not installed; falling through directly to Vast REST API")

    if _stop_vast_via_api(inst_id, action=act):
        return True

    notify_send(
        f"Vast.ai `{act}` failed for instance `{inst_id}` after CLI + REST API attempts:\n"
        f"{last or '(no output)'}\nInstance may still be billing!",
        title=f"{proj} {_run_id()} shutdown failed",
    )
    olog("[shutdown] Vast.ai automatic shutdown failed; notification sent")
    return False


def _stop_colab(*, try_colab_runtime: bool = True) -> bool:
    """Trigger Colab runtime release via watchdog context, google.colab, or TBE endpoint."""
    wd_flag = os.environ.get("VR_COLAB_WATCHDOG", "").strip()
    if wd_flag == "1":
        olog("[shutdown] Colab watchdog active; runtime.unassign() will run upon exit")
        return True
    if try_colab_runtime:
        from velarun.host.colab_watchdog import call_colab_runtime_unassign

        ok, note = call_colab_runtime_unassign()
        if ok:
            olog(f"[shutdown] Colab runtime.unassign() triggered ({note})")
            return True
        olog(f"[shutdown] Subprocess runtime.unassign() unavailable ({note})")
    tbe = os.environ.get("TBE_RUNTIME_ADDR", "").strip()
    if tbe:
        base = tbe if "://" in tbe else f"http://{tbe}"
        url = base.rstrip("/") + "/unassign"
        req = urllib.request.Request(
            url,
            data=b"",
            method="POST",
            headers={"Metadata-Flavor": "Google", "X-Colab-Tunnel": "Google"},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                if 200 <= int(getattr(r, "status", 200)) < 300:
                    olog("[shutdown] Colab TBE unassign endpoint triggered")
                    return True
        except Exception as exc:
            olog(f"[shutdown] TBE unassign failed: {type(exc).__name__}: {exc}")
    rid = _run_id()
    proj = os.environ.get("VR_PROJECT_NAME", "velarun")
    notify_send(
        "Colab subprocess is outside watchdog Kernel context; unassign did not succeed.",
        title=f"{proj} {rid} shutdown warning",
    )
    olog("[shutdown] Colab automatic release failed; notification sent")
    return False


def stop_pod(keep_pod: bool = False, *, try_colab_runtime: bool = True) -> bool:
    """Stop or destroy the current cloud instance (Colab / Vast.ai / RunPod)."""
    keep_env = os.environ.get("VR_KEEP_POD", "").strip().lower()
    if keep_pod or keep_env in ("1", "true", "yes"):
        olog("KEEP_POD=1 -> skipping automatic shutdown (instance stays alive)")
        return True
    if is_colab():
        return _stop_colab(try_colab_runtime=try_colab_runtime)
    if is_vast():
        return _stop_vast()
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    if not pod_id:
        olog("[shutdown] RUNPOD_POD_ID not set; cannot auto-stop")
        proj = os.environ.get("VR_PROJECT_NAME", "velarun")
        notify_send(
            "RUNPOD_POD_ID not set; automatic stop skipped and pod may still be billing.",
            title=f"{proj} {_run_id()} shutdown failed",
        )
        return False
    cmds = stop_cmds(pod_id)
    last = ""
    for attempt in (1, 2, 3):
        cmd = cmds[min(attempt - 1, len(cmds) - 1)]
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
            out = ((r.stdout or "") + (r.stderr or "")).strip()
            last = out[-300:]
            if r.returncode == 0 and not _looks_bogus(out):
                olog(f"[shutdown] `{cmd}` issued (attempt {attempt}); pod stopping")
                return True
            olog(f"[shutdown] RunPod attempt {attempt} failed rc={r.returncode}: {last}")
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            olog(f"[shutdown] RunPod attempt {attempt} exception: {last}")
        time.sleep(10)
    if _stop_via_api(pod_id):
        return True
    proj = os.environ.get("VR_PROJECT_NAME", "velarun")
    notify_send(
        f"Commands {' / '.join(f'`{c}`' for c in cmds)} failed 3 times:\n{last or '(no output)'}\n"
        f"`runpodctl stop pod {pod_id}` and GraphQL API both failed; pod may still be billing.",
        title=f"{proj} {_run_id()} shutdown failed",
    )
    olog("[shutdown] RunPod automatic shutdown failed; notification sent")
    return False


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--help" in args or "-h" in args:
        print("Usage: vr-pod [--keep-pod]")
        return 0
    keep = "--keep-pod" in args
    return 0 if stop_pod(keep_pod=keep) else 1


if __name__ == "__main__":
    sys.exit(main())
