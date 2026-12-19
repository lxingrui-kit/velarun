#!/usr/bin/env python3
"""Colab kernel watchdog: mounts Google Drive, runs a project command in a
supervised session with hard wall-clock limits, and unconditionally unassigns
the Colab runtime in `finally:` so Pro+ compute units are never leaked.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
import shlex
import signal
import subprocess
import sys
import threading

_SECRET_KEYS = (
    "HF_TOKEN",
    "GITHUB_TOKEN",
    "FEISHU_WEBHOOK",
    "FEISHU_SECRET",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ENDPOINT_URL",
    "AWS_DEFAULT_REGION",
    "B2_BUCKET",
    "VR_STORE_DIR",
    "VR_RCLONE_REMOTE",
    "VR_GIT_REPO",
    "VR_GIT_USER",
    "VR_GIT_EMAIL",
)


def _truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on")


def load_env_file(path: str, purge: bool = False) -> int:
    """Load unset environment variables from a key=value file; optionally delete it."""
    if not path or not os.path.isfile(path):
        return 0
    loaded = 0
    try:
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                ln = raw.strip()
                if not ln or ln.startswith("#") or "=" not in ln:
                    continue
                if ln.startswith("export "):
                    ln = ln[7:].strip()
                k, _, v = ln.partition("=")
                k = k.strip()
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                if k and not os.environ.get(k):
                    os.environ[k] = v
                    loaded += 1
    finally:
        if purge:
            try:
                os.remove(path)
            except OSError:
                pass
    return loaded


def load_colab_userdata(keys=_SECRET_KEYS) -> int:
    """Populate missing env vars from Google Colab Secrets; no-op outside Colab."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
    except Exception:
        return 0
    loaded = 0
    for k in keys:
        if os.environ.get(k):
            continue
        try:
            val = userdata.get(k)
        except Exception:
            continue
        if val:
            os.environ[k] = str(val).strip()
            loaded += 1
    return loaded


def ensure_drive(store_dir: str, force_remount: bool = False) -> bool:
    """Ensure Drive is mounted (when under /content/drive) and store_dir is writable."""
    need_mount = store_dir.startswith("/content/drive") or not os.path.isabs(store_dir)
    if need_mount and not os.path.isdir("/content/drive/MyDrive"):
        try:
            from google.colab import drive  # type: ignore[import-not-found]

            print("[watchdog] 挂载 Google Drive → /content/drive", flush=True)
            drive.mount("/content/drive", force_remount=force_remount)
        except Exception as exc:
            print(
                f"[watchdog][ERROR] Drive 挂载失败: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return False
    try:
        os.makedirs(store_dir, exist_ok=True)
        probe = os.path.join(store_dir, f".mount_probe.{os.getpid()}")
        with open(probe, "wb") as fh:
            fh.write(b"ok")
        os.remove(probe)
        return True
    except OSError as exc:
        print(
            f"[watchdog][ERROR] 存储目录不可写 {store_dir}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return False


def ensure_repo(
    workdir: str,
    git_repo: str = "",
    branch: str = "main",
    repo_dir: str | None = None,
) -> str:
    """Locate or clone/pull repository and return its directory path."""
    cwd_abs = os.path.abspath(os.getcwd())
    if repo_dir is None:
        if os.path.isfile(os.path.join(cwd_abs, "run.sh")) and os.path.isdir(
            os.path.join(cwd_abs, ".git")
        ):
            repo_dir = cwd_abs
        elif git_repo:
            repo_name = git_repo.rstrip("/").split("/")[-1].removesuffix(".git")
            repo_dir = os.path.join(workdir, repo_name)
        else:
            repo_dir = cwd_abs

    in_colab_vm = os.name != "nt" and bool(
        os.environ.get("COLAB_RELEASE_TAG") or os.path.isdir("/var/colab")
    )
    skip_pull = _truthy(os.environ.get("VR_SKIP_GIT_PULL"))

    if not os.path.isdir(os.path.join(repo_dir, ".git")):
        if not git_repo:
            os.makedirs(repo_dir, exist_ok=True)
            return repo_dir
        os.makedirs(workdir, exist_ok=True)
        tok = os.environ.get("GITHUB_TOKEN", "").strip()
        url = (
            f"https://x-access-token:{tok}@github.com/{git_repo}.git"
            if tok
            else f"https://github.com/{git_repo}.git"
        )
        print(f"[watchdog] 克隆 {git_repo} → {repo_dir}", flush=True)
        r = subprocess.run(
            ["git", "clone", "-q", "--filter=blob:none", "--branch", branch, url, repo_dir],
            check=False,
        )
        if r.returncode != 0:
            r = subprocess.run(["git", "clone", "-q", "--branch", branch, url, repo_dir], check=False)
        if r.returncode != 0:
            raise RuntimeError(f"git clone {git_repo} 失败 rc={r.returncode}")
    elif in_colab_vm and not skip_pull:
        subprocess.run(
            ["git", "-C", repo_dir, "pull", "--rebase", "--autostash", "-q"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    os.chdir(repo_dir)
    return repo_dir


def call_colab_runtime_unassign() -> tuple[bool, str]:
    """Invoke `google.colab.runtime.unassign()`, handling non-IPython subprocess AttributeError safely.

    In non-IPython Python subprocesses, `runtime.unassign()` sends the HTTP `/unassign` request
    and then fails inside `eval_js` because IPython `kernel` is absent; that `AttributeError`
    means the unassign request itself already succeeded.
    """
    try:
        from google.colab import runtime  # type: ignore[import-not-found]
    except Exception as exc:
        return False, f"import failed: {type(exc).__name__}: {exc}"
    try:
        runtime.unassign()
        return True, "ok"
    except AttributeError as exc:
        if "kernel" in str(exc).lower():
            return True, f"http-unassign-ok (non-ipython: {exc})"
        return False, f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def unassign_runtime(keep_pod: bool = False) -> bool:
    """Release the Colab runtime immediately to stop CU billing."""
    sync_fn = getattr(os, "sync", None)
    if callable(sync_fn):
        try:
            sync_fn()
        except OSError:
            pass
    if keep_pod or _truthy(os.environ.get("VR_KEEP_POD")):
        print("[watchdog] KEEP_POD=1 → 跳过 runtime.unassign()（实例保持运行）", flush=True)
        return True
    ok, note = call_colab_runtime_unassign()
    if ok:
        print(f"[watchdog] 触发 runtime.unassign() 释放 Colab GPU ({note})", flush=True)
        return True
    print(
        f"[watchdog] runtime.unassign() 异常 ({note})，尝试 TBE 兜底",
        file=sys.stderr,
        flush=True,
    )
    prev_cr = os.environ.pop("VR_COLAB_WATCHDOG", None)
    os.environ["VR_PLATFORM"] = "colab"
    try:
        from velarun.host.shutdown import stop_pod

        return bool(stop_pod(try_colab_runtime=False))
    except Exception as exc:
        print(
            f"[watchdog][ERROR] TBE 关机兜底失败: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return False
    finally:
        if prev_cr is not None:
            os.environ["VR_COLAB_WATCHDOG"] = prev_cr


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        if os.name != "nt":
            os.killpg(proc.pid, sig)
        else:
            proc.send_signal(sig)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass


def run_with_watchdog(
    cmd: list[str],
    cwd: str,
    env: dict[str, str],
    max_hours: float,
    grace_sec: float = 1200.0,
    log_path: str | None = None,
) -> int:
    """Launch `cmd` in a new process group and enforce TERM -> KILL on timeout."""
    max_sec = max(60.0, float(max_hours) * 3600.0)
    popen_kw: dict = {
        "cwd": cwd,
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if os.name != "nt":
        popen_kw["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kw)

    timed_out = threading.Event()
    done = threading.Event()

    def _timer_fn() -> None:
        if done.wait(max_sec):
            return
        timed_out.set()
        print(
            f"\n[watchdog] 达到硬墙钟上限 ({max_hours:.2f}h)，"
            "发送 SIGTERM 触发 finalize 归档与关机",
            file=sys.stderr,
            flush=True,
        )
        _signal_group(proc, signal.SIGTERM)
        if not done.wait(grace_sec):
            print(
                f"[watchdog] 宽限期 {grace_sec:.0f}s 到期仍未退出，发送 SIGKILL",
                file=sys.stderr,
                flush=True,
            )
            _signal_group(proc, signal.SIGKILL)

    wd = threading.Thread(target=_timer_fn, daemon=True)
    wd.start()

    log_fh = None
    if log_path:
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            log_fh = open(log_path, "a", encoding="utf-8")
        except OSError:
            log_fh = None

    from velarun.logging.term import OomLogDeduplicator, reset_console_color

    reset_console_color()
    oom_dedup = OomLogDeduplicator(window_s=10.0)

    def _drain_stdout() -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                if log_fh is not None:
                    log_fh.write(line)
                    log_fh.flush()
                for out_ln in oom_dedup.filter_line(line):
                    sys.stdout.write(out_ln)
                sys.stdout.flush()
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()

    try:
        rc = proc.wait()
        done.set()
        reader.join(timeout=2.0)
        if reader.is_alive():
            # Orphan grandchild inherited stdout pipe FD; kill process group so watchdog never hangs.
            _signal_group(proc, signal.SIGKILL)
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except OSError:
                pass
            reader.join(timeout=2.0)
        if timed_out.is_set() and rc == 0:
            rc = 124
        return rc
    except KeyboardInterrupt:
        print(
            "\n[watchdog] 收到中断信号，转发 SIGTERM 等待收尾",
            file=sys.stderr,
            flush=True,
        )
        _signal_group(proc, signal.SIGTERM)
        try:
            return proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            _signal_group(proc, signal.SIGKILL)
            return 130
    finally:
        done.set()
        if log_fh is not None:
            log_fh.close()
        wd.join(timeout=2.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Colab 看门狗包装器：挂载 Drive、执行运行命令，并确保收尾自动 unassign。"
    )
    ap.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="看门狗硬墙钟上限（小时）；默认 VR_MAX_HOURS + 0.75（约 22.25h）",
    )
    ap.add_argument(
        "--grace-sec",
        type=float,
        default=1200.0,
        help="超时发 SIGTERM 后等待收尾的最大秒数（默认 1200）",
    )
    ap.add_argument(
        "--keep-pod",
        action="store_true",
        help="仅排查用：结束时不调 runtime.unassign()",
    )
    ap.add_argument(
        "--workdir",
        default=os.environ.get("VR_WORKDIR") or "/content",
    )
    ap.add_argument(
        "--store-dir",
        default=os.environ.get("VR_STORE_DIR") or "/content/drive/MyDrive/velarun-store",
    )
    ap.add_argument("--env-file", default="/tmp/.vr_colab_env")
    ap.add_argument(
        "--git-repo",
        default=os.environ.get("VR_GIT_REPO") or "",
    )
    ap.add_argument("--branch", default=os.environ.get("VR_GIT_BRANCH", "main"))
    ap.add_argument("--repo-dir", default=None, help="显式指定本地仓库目录")
    ap.add_argument(
        "--skip-drive-check",
        action="store_true",
        help="仅测试/特殊情况用：跳过 Drive 可写校验",
    )
    ap.add_argument(
        "--cmd",
        default=None,
        help="覆盖执行的命令（默认 bash run.sh --no-tmux）",
    )
    ap.add_argument(
        "run_args",
        nargs=argparse.REMAINDER,
        help="透传给 run.sh 的参数（可前置 `--`）",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if argv is None and len(sys.argv) <= 1:
        raw_env = os.environ.get("VR_WATCHDOG_ARGS", "").strip()
        if raw_env:
            argv = shlex.split(raw_env)
    args = parse_args(argv)
    run_args = list(args.run_args or [])
    if run_args and run_args[0] == "--":
        run_args = run_args[1:]

    keep_pod = bool(args.keep_pod or _truthy(os.environ.get("VR_KEEP_POD")))
    try:
        load_env_file(args.env_file, purge=os.path.abspath(args.env_file).startswith("/tmp/"))
        load_colab_userdata()

        store_dir = (os.environ.get("VR_STORE_DIR") or args.store_dir).strip()
        if not args.skip_drive_check:
            ok_drive = ensure_drive(store_dir)
            allow_b2 = os.environ.get("VR_ALLOW_B2_WRITE") == "1"
            if not ok_drive and not allow_b2:
                raise RuntimeError(
                    f"Drive 不可写 ({store_dir}) → 拒绝启动任务（随后自动关机）"
                )
        repo_dir = ensure_repo(args.workdir, args.git_repo, args.branch, repo_dir=args.repo_dir)

        soft_h = float(os.environ.get("VR_MAX_HOURS") or "21.5")
        hard_h = float(args.max_hours) if args.max_hours is not None else (soft_h + 0.75)

        child_env = dict(os.environ)
        child_env["VR_PLATFORM"] = "colab"
        child_env["IS_COLAB"] = "1"
        child_env["VR_COLAB_WATCHDOG"] = "1"
        child_env["PYTHONUNBUFFERED"] = "1"
        child_env.setdefault("VR_COLOR", "1")
        child_env["VR_WORKDIR"] = args.workdir
        child_env["VR_STORE_DIR"] = store_dir
        child_env.setdefault("VR_MAX_HOURS", f"{soft_h:g}")
        if keep_pod:
            child_env["VR_KEEP_POD"] = "1"

        if args.cmd:
            cmd = shlex.split(args.cmd)
        else:
            cmd = ["bash", "run.sh", "--no-tmux", *run_args]

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        log_path = (
            os.path.join(store_dir, "live", f"watchdog_{stamp}.log")
            if not args.skip_drive_check and os.path.isdir(store_dir)
            else None
        )
        print(f"[watchdog] {' '.join(cmd)} (max={hard_h:.1f}h)", flush=True)
        rc = run_with_watchdog(
            cmd=cmd,
            cwd=repo_dir,
            env=child_env,
            max_hours=hard_h,
            grace_sec=args.grace_sec,
            log_path=log_path,
        )
        print(f"[watchdog] exit rc={rc}", flush=True)
        return rc
    finally:
        unassign_runtime(keep_pod=keep_pod)


if __name__ == "__main__":
    sys.exit(main())
