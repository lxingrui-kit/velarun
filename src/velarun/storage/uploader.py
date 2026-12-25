#!/usr/bin/env python3
"""Non-blocking background uploader daemon.

Producers write tiny JSON task descriptors into `<state_dir>/.upq/` (µs latency);
worker threads tar/upload artifacts asynchronously, retry transient errors, and
drain pending work cleanly on SIGTERM.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import glob
import hashlib
import json
import os
import shutil
import signal
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from typing import Any, Callable

from velarun.host.live_status import LiveStatusRenderer
from velarun.logging import livelog as live
from velarun.storage.sync import DirStoreClient, DualTrackSync, SyncConfig

HEARTBEAT_S = 3.0
RETRIES = 3
JSONL_STEP = 256 * 1024
PARTIAL_STEP = 32 * 1024
_ACTIVE_TTL_S = 60.0


def is_active(state_dir: str | None = None, *, ttl_s: float = _ACTIVE_TTL_S) -> bool:
    """Return True if a background uploader daemon is currently alive and heartbeating."""
    sd = state_dir or os.environ.get("VR_STATE_DIR") or os.path.join(os.getcwd(), "logs", "runner")
    sp = os.path.join(sd, "uploader.json")
    if not os.path.isfile(sp):
        return False
    try:
        with open(sp, encoding="utf-8") as fh:
            doc = json.load(fh)
        if not isinstance(doc, dict) or doc.get("stopped"):
            return False
        updated = float(doc.get("updated") or 0.0)
        if (time.time() - updated) > float(ttl_s):
            return False
        pid = int(doc.get("pid") or 0)
        if pid > 0:
            try:
                os.kill(pid, 0)
            except OSError:
                return False
        return True
    except (OSError, ValueError):
        return False


def publish_file(
    path: str | os.PathLike[str],
    *,
    root: str | os.PathLike[str] | None = None,
    state_dir: str | None = None,
    sync: DualTrackSync | None = None,
    silent: bool | None = None,
    force: bool = False,
) -> bool:
    """Publish a single file via the active uploader queue (or direct sync fallback)."""
    p = os.path.abspath(str(path))
    if not os.path.isfile(p):
        return False
    base_root = os.path.abspath(str(root)) if root else (sync.root if sync is not None else os.getcwd())
    try:
        rel = os.path.relpath(p, base_root).replace("\\", "/")
    except ValueError:
        return False
    if rel.startswith(".."):
        return False
    sd = state_dir or (sync.cfg.state_dir if sync is not None else None) or os.environ.get("VR_STATE_DIR") or os.path.join(base_root, "logs", "runner")
    if is_active(sd):
        task: dict[str, Any] = {"kind": "file", "rel": rel, "force": bool(force)}
        if silent is not None:
            task["silent"] = bool(silent)
        enqueue(task, state_dir=sd)
        return True
    s = sync or DualTrackSync(SyncConfig(workdir=base_root, state_dir=sd))
    if not s.store_configured(write=True):
        return False
    try:
        client = s.client()
        bucket = s.store_bucket()
        failed = s.upload_files(client, bucket, [rel], s.run_id(), latest=True, force=force, jobs=1)
        return int(failed) == 0
    except Exception:
        return False


def enqueue(task: dict, qdir: str | None = None, state_dir: str | None = None) -> str:
    """Atomically enqueue an upload task dict; returns queue filename."""
    if qdir is None:
        sd = state_dir or os.environ.get("VR_STATE_DIR") or os.path.join(os.getcwd(), "logs", "runner")
        qdir = os.path.join(sd, ".upq")
    os.makedirs(qdir, exist_ok=True)
    body = json.dumps(task, ensure_ascii=False, sort_keys=True)
    h = hashlib.sha1(body.encode()).hexdigest()[:12]
    ns = time.time_ns()
    name = f"{ns:020d}-{h}.json"
    tmp = os.path.join(qdir, f".tmp-{name}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(body)
    os.replace(tmp, os.path.join(qdir, name))
    return name


def pending(qdir: str) -> int:
    if not os.path.isdir(qdir):
        return 0
    return sum(
        1
        for n in os.listdir(qdir)
        if n.startswith(".work-")
        or (n.endswith(".json") and not n.startswith((".err-", ".tmp-")))
    )


class BackgroundUploader:
    """Multi-worker async uploader with heartbeat, live status mirror, and step-ckpt mirroring."""

    def __init__(
        self,
        sync: DualTrackSync | None = None,
        *,
        run_id: str | None = None,
        group: str = "",
        workers: int = 4,
        interval: float = 4.0,
        tmp_dir: str | None = None,
        drain_on_stop: bool = False,
        drain_timeout: float = 1800.0,
        dry: bool = False,
        force_reupload: bool = False,
        live_status_fn: Callable[..., Any] | None = None,
        live_renderer: LiveStatusRenderer | None = None,
    ) -> None:
        self.sync = sync or DualTrackSync()
        self.root = self.sync.root
        self.state_dir = self.sync.cfg.state_dir
        self.qdir = os.path.join(self.state_dir, ".upq")
        self.state_path = os.path.join(self.state_dir, "uploader.json")
        self.run_id = run_id or self.sync.run_id()
        self.group = group
        self.workers = max(1, int(workers))
        self.interval = float(interval)
        self.tmp_dir = tmp_dir
        self.drain_on_stop = drain_on_stop
        self.drain_timeout = float(drain_timeout)
        self.dry = dry
        self.force_reupload = bool(force_reupload)
        self.live_status_fn = live_status_fn
        self.live_renderer = live_renderer or LiveStatusRenderer(
            project_name=os.environ.get("VR_PROJECT_NAME", "velarun"),
            namespace=self.sync.cfg.namespace,
            log_subdir=os.path.relpath(self.state_dir, self.root).replace("\\", "/")
            if os.path.isabs(self.state_dir)
            else self.state_dir,
        )

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._q_cond = threading.Condition()
        self._stats = {"done": 0, "failed": 0, "bytes": 0.0, "started": time.time()}
        self._inflight = 0
        self._inflight_lock = threading.Lock()
        self._uploaded_file_sig: dict[str, tuple[int, int]] = {}

    def _notify_workers(self) -> None:
        with self._q_cond:
            self._q_cond.notify_all()

    @staticmethod
    def _parse_attempt(name: str) -> tuple[int, str]:
        if name.startswith(".retry"):
            head, _, rest = name.partition("-")
            try:
                return int(head[len(".retry"):]), rest
            except ValueError:
                return 0, rest
        return 0, name

    @staticmethod
    def _orig_name(work_path: str) -> str:
        name = os.path.basename(work_path)
        return name[len(".work-"):] if name.startswith(".work-") else name

    @staticmethod
    def _move(src: str, dst: str, tries: int = 4) -> bool:
        for i in range(tries):
            try:
                os.replace(src, dst)
                return True
            except OSError:
                if i == tries - 1:
                    return False
                time.sleep(0.2 * (i + 1))
        return False

    def _claim(self) -> tuple[str, int] | None:
        for name in sorted(os.listdir(self.qdir)):
            if not name.endswith(".json") or name.startswith((".work-", ".err-", ".tmp-")):
                continue
            attempt, orig = self._parse_attempt(name)
            src = os.path.join(self.qdir, name)
            dst = os.path.join(self.qdir, f".work-{orig}")
            try:
                os.replace(src, dst)
            except OSError:
                continue
            return dst, attempt
        return None

    def _requeue_stale(self) -> int:
        n = 0
        for name in sorted(os.listdir(self.qdir)):
            if not name.startswith(".work-"):
                continue
            orig = name[len(".work-"):]
            try:
                os.replace(os.path.join(self.qdir, name), os.path.join(self.qdir, orig))
                n += 1
            except OSError:
                pass
        return n

    def _do(self, task: dict, client, bucket: str) -> tuple[bool, float]:
        kind = task.get("kind")
        if kind == "ckpt":
            d = task["dir"] if os.path.isabs(task["dir"]) else os.path.join(self.root, task["dir"])
            if not os.path.isdir(d):
                return True, 0.0
            if task.get("shallow"):
                files = [
                    os.path.relpath(os.path.join(d, fn), self.root).replace("\\", "/")
                    for fn in sorted(os.listdir(d))
                    if os.path.isfile(os.path.join(d, fn))
                ]
            else:
                files = []
                for dirpath, dirnames, filenames in os.walk(d):
                    dirnames[:] = [x for x in dirnames if x != "__pycache__"]
                    for fn in filenames:
                        files.append(
                            os.path.relpath(os.path.join(dirpath, fn), self.root).replace("\\", "/")
                        )
            if not files:
                return True, 0.0
            try:
                mb = sum(os.path.getsize(os.path.join(self.root, f)) for f in files) / 1e6
            except FileNotFoundError:
                files = [f for f in files if os.path.isfile(os.path.join(self.root, f))]
                if not files:
                    return True, 0.0
                mb = sum(os.path.getsize(os.path.join(self.root, f)) for f in files) / 1e6
            if not self.dry:
                try:
                    failed = self.sync.upload_files(
                        client, bucket, files, self.run_id, latest=True, force=True, jobs=1
                    )
                except FileNotFoundError:
                    return True, 0.0
                if failed:
                    raise RuntimeError(f"上传失败 {failed} 个文件：{task.get('tag') or d}")
            return True, mb
        if kind == "arm":
            tag = task["tag"]
            ckpt_dir = os.path.join(self.root, task["ckpt_dir"])
            adapter_dir = os.path.join(self.root, task.get("adapter_dir") or "")
            tmp = tempfile.mkdtemp(prefix="vr_up_", dir=self.tmp_dir)
            try:
                dirs = [d for d in sorted(glob.glob(f"{ckpt_dir}_ep*")) if os.path.isdir(d)]
                if adapter_dir and os.path.isdir(adapter_dir):
                    dirs.append(adapter_dir)
                if not dirs:
                    return True, 0.0
                out = os.path.join(tmp, f"{tag}_ckpts.tar.gz")
                with tarfile.open(out, "w:gz", compresslevel=3) as tf:
                    for d in dirs:
                        tf.add(d, arcname=os.path.basename(d.rstrip("/\\")))
                mb = os.path.getsize(out) / 1e6
                key = f"{self.sync.cfg.b2_prefix}/runs/{self.run_id}/ckpts/{tag}_ckpts.tar.gz"
                if not self.dry:
                    wclient = getattr(client, "write_target", client)
                    wclient.upload_file(out, bucket, key)
                return True, mb
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        if kind == "file":
            rel = task["rel"]
            path = os.path.join(self.root, rel)
            if not os.path.exists(path):
                return True, 0.0
            try:
                st = os.stat(path)
                sig = (int(st.st_size), int(st.st_mtime_ns))
            except FileNotFoundError:
                return True, 0.0
            except OSError:
                return True, 0.0
            force = bool(task.get("force", self.force_reupload))
            if not force:
                with self._lock:
                    if self._uploaded_file_sig.get(rel) == sig:
                        return True, 0.0
            mb = sig[0] / 1e6
            if not self.dry:
                try:
                    failed = self.sync.upload_files(
                        client, bucket, [rel], self.run_id, latest=True, force=force, jobs=1
                    )
                except FileNotFoundError:
                    # Benign race: worker removed finished .partial.jsonl mid-upload
                    return True, 0.0
                if failed:
                    if not os.path.exists(path):
                        # Sidecar vanished during upload_files (e.g. cleanup_partial)
                        return True, 0.0
                    raise RuntimeError(f"上传失败 {rel}")
            with self._lock:
                self._uploaded_file_sig[rel] = sig
            return True, mb
        raise ValueError(f"未知任务类型 {kind!r}")

    @staticmethod
    def _read_task(work: str, tries: int = 3) -> dict[str, Any]:
        for i in range(tries):
            try:
                with open(work, encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, ValueError):
                if i >= tries - 1:
                    raise
                time.sleep(0.1 * (i + 1))
        return {}

    def _worker(self, client, bucket: str) -> None:
        while True:
            claimed = self._claim()
            if claimed is None:
                if self._stop.is_set() and (not self.drain_on_stop or pending(self.qdir) == 0):
                    return
                wait_s = 0.25 if self._stop.is_set() else 2.0
                with self._q_cond:
                    if not self._stop.is_set():
                        self._q_cond.wait(timeout=wait_s)
                    else:
                        self._q_cond.wait(timeout=wait_s)
                continue
            work, attempt = claimed
            with self._inflight_lock:
                self._inflight += 1
            ok = False
            mb = 0.0
            try:
                task = self._read_task(work)
                ok, mb = self._do(task, client, bucket)
            except Exception as exc:
                print(
                    f"[up] 失败 {os.path.basename(work)}（第 {attempt + 1} 次）: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                print(traceback.format_exc().strip().splitlines()[-1], flush=True)
                live.warn(f"{self._orig_name(work)}（第 {attempt + 1} 次失败：{type(exc).__name__}）")
            finally:
                with self._inflight_lock:
                    self._inflight -= 1
            if ok:
                with self._lock:
                    self._stats["done"] += 1
                    self._stats["bytes"] += mb
                if attempt:
                    live.recovered(self._orig_name(work), attempt + 1)
                try:
                    os.remove(work)
                except OSError:
                    pass
            elif attempt + 1 < RETRIES:
                if self._move(work, os.path.join(self.qdir, f".retry{attempt + 1}-{self._orig_name(work)}")):
                    time.sleep(min(2 ** attempt, 10))
            else:
                with self._lock:
                    self._stats["failed"] += 1
                live.fail(f"{self._orig_name(work)} 连试 {RETRIES} 次仍失败")
                self._move(work, os.path.join(self.qdir, f".err-{self._orig_name(work)}"))

    def _scan_results(
        self,
        seen: dict[str, tuple[int, int]],
        *,
        flush_all: bool = False,
        counts: dict[str, int] | None = None,
    ) -> int:
        if not self.group:
            if counts is not None:
                counts["noisy"] = 0
                counts["silent"] = 0
            return 0
        res_root = os.path.join(self.root, "results")
        if not os.path.isdir(res_root):
            if counts is not None:
                counts["noisy"] = 0
                counts["silent"] = 0
            return 0
        scan_dirs: list[str] = []
        exact = os.path.join(res_root, self.group)
        if os.path.isdir(exact):
            scan_dirs.append(exact)
        prefix = f"{self.group}_"
        try:
            for ent in sorted(os.listdir(res_root)):
                if ent.startswith(prefix):
                    cand = os.path.join(res_root, ent)
                    if os.path.isdir(cand):
                        scan_dirs.append(cand)
        except OSError:
            pass
        if not scan_dirs:
            if counts is not None:
                counts["noisy"] = 0
                counts["silent"] = 0
            return 0
        n = 0
        noisy = 0
        silent_n = 0
        for d in scan_dirs:
            for dirpath, dirnames, filenames in os.walk(d):
                dirnames.sort()
                for name in sorted(filenames):
                    if not name.endswith(".json") and not name.endswith(".jsonl"):
                        continue
                    p = os.path.join(dirpath, name)
                    try:
                        st = os.stat(p)
                        size = int(st.st_size)
                        sig = (size, int(st.st_mtime_ns))
                    except OSError:
                        continue
                    rel = os.path.relpath(p, self.root).replace("\\", "/")
                    prev_sig = seen.get(rel)
                    if prev_sig == sig:
                        continue
                    if prev_sig is not None and size == 0:
                        continue
                    is_partial = name.endswith(".partial.jsonl")
                    prev_size = prev_sig[0] if isinstance(prev_sig, tuple) else (int(prev_sig) if prev_sig is not None else None)
                    if (
                        not flush_all
                        and not is_partial
                        and name.endswith(".jsonl")
                        and prev_size is not None
                        and size - prev_size < JSONL_STEP
                    ):
                        continue
                    seen[rel] = sig
                    task: dict[str, Any] = {"kind": "file", "rel": rel}
                    if is_partial:
                        task["silent"] = True
                    enqueue(task, qdir=self.qdir)
                    n += 1
                    if is_partial:
                        silent_n += 1
                    else:
                        noisy += 1
                    if name.endswith(".json") and os.path.exists(p + ".jsonl"):
                        try:
                            tst = os.stat(p + ".jsonl")
                            tail_sig = (int(tst.st_size), int(tst.st_mtime_ns))
                        except OSError:
                            continue
                        seen[rel + ".jsonl"] = tail_sig
                        enqueue({"kind": "file", "rel": rel + ".jsonl"}, qdir=self.qdir)
                        n += 1
                        noisy += 1
        if n > 0:
            self._notify_workers()
        if counts is not None:
            counts["noisy"] = noisy
            counts["silent"] = silent_n
        return n

    def _write_state(self, seen: dict) -> None:
        os.makedirs(self.state_dir, exist_ok=True)
        payload = {
            "run_id": self.run_id,
            "pid": os.getpid(),
            "updated": time.time(),
            "queued": pending(self.qdir),
            "workers": self.workers,
            "done": self._stats["done"],
            "failed": self._stats["failed"],
            "bytes": self._stats["bytes"],
            "stopped": self._stop.is_set(),
            "results_seen": len(seen),
        }
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, self.state_path)

    def _write_live_status(self, seen: dict) -> None:
        sdir = self.sync.store_dir()
        if not sdir:
            return
        if self.live_status_fn is not None:
            try:
                self.live_status_fn(
                    self,
                    self.run_id,
                    seen,
                    stats=dict(self._stats),
                    queued=pending(self.qdir),
                    root=self.root,
                )
            except Exception:
                pass
            return
        self.live_renderer.write(
            store_dir=sdir,
            root=self.root,
            run_id=self.run_id,
            group=self.group,
            seen_count=len(seen),
            stats=dict(self._stats),
            queued=pending(self.qdir),
        )

    def stop(self) -> None:
        self._stop.set()
        self._notify_workers()

    def run(self) -> int:
        os.makedirs(self.state_dir, exist_ok=True)
        os.makedirs(self.qdir, exist_ok=True)
        bucket = ""
        client = None
        if not self.dry:
            if not self.sync.store_configured(write=True):
                print("[up] 未配置可写存储 —— 上传器不启动", flush=True)
                return 0
            bucket = self.sync.store_bucket()
            client = self.sync.client()

        seen: dict[str, tuple[int, int]] = {}
        self._requeue_stale()
        threads = [
            threading.Thread(target=self._worker, args=(client, bucket), daemon=True)
            for _ in range(self.workers)
        ]
        for t in threads:
            t.start()

        last_live = 0.0
        while not self._stop.is_set():
            self._scan_results(seen)
            self._write_state(seen)
            now = time.time()
            if not self.dry and now - last_live >= 20.0:
                self._write_live_status(seen)
                last_live = now
            if self._stop.wait(self.interval):
                break

        deadline = time.time() + self.drain_timeout
        if self.drain_on_stop:
            self._scan_results(seen, flush_all=True)
            while (pending(self.qdir) > 0 or self._inflight > 0) and time.time() < deadline:
                self._scan_results(seen, flush_all=True)
                self._write_state(seen)
                time.sleep(0.5)
        for t in threads:
            t.join(timeout=max(5.0, deadline - time.time() + 5.0))
        self._write_state(seen)
        if not self.dry:
            self._write_live_status(seen)
        return 0 if self._stats["failed"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Background parallel artifact uploader.")
    ap.add_argument("--workdir", default=os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
    ap.add_argument("--state-dir", default=os.environ.get("VR_STATE_DIR") or None)
    ap.add_argument("--namespace", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--group", default=os.environ.get("VR_RESULTS_GROUP", ""))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("VR_UPLOAD_WORKERS", "4")))
    ap.add_argument("--interval", type=float, default=4.0)
    ap.add_argument("--tmp-dir", default=None)
    ap.add_argument("--drain-on-stop", action="store_true")
    ap.add_argument("--drain-timeout", type=float, default=1800.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)

    cfg = SyncConfig(workdir=args.workdir, namespace=args.namespace or "", state_dir=args.state_dir or "")
    sync = DualTrackSync(cfg)
    up = BackgroundUploader(
        sync,
        run_id=args.run_id,
        group=args.group,
        workers=args.workers,
        interval=args.interval,
        tmp_dir=args.tmp_dir,
        drain_on_stop=args.drain_on_stop,
        drain_timeout=args.drain_timeout,
        dry=args.dry,
    )
    if args.status:
        try:
            with open(up.state_path, encoding="utf-8") as f:
                print(json.dumps(json.load(f), ensure_ascii=False, indent=1))
        except OSError:
            print("no state")
        print(f"queue={pending(up.qdir)}")
        return 0

    signal.signal(signal.SIGTERM, lambda *_: up.stop())
    signal.signal(signal.SIGINT, lambda *_: up.stop())
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: up.stop())
    return up.run()


if __name__ == "__main__":
    sys.exit(main())
