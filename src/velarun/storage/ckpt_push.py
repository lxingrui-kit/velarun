"""Producer-side checkpoint push helper (enqueue async upload, fallback to sync)."""
from __future__ import annotations

import os
import time

from velarun.storage.uploader import enqueue as _enqueue


class CkptPusher:
    """Pushes saved checkpoint directories or result files without blocking training."""

    def __init__(self, workdir: str | None = None, state_dir: str | None = None) -> None:
        self.root = os.path.abspath(workdir or os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
        self.state_dir = os.path.abspath(
            state_dir or os.environ.get("VR_STATE_DIR") or os.path.join(self.root, "logs", "runner")
        )
        self._noted = False

    def enabled(self) -> bool:
        flag = (os.environ.get("VR_CKPT_PUSH") or "1").strip().lower()
        if flag in ("0", "false", "no", "off"):
            return False
        if not os.environ.get("VR_RUN_ID"):
            return False
        has_store = bool((os.environ.get("VR_STORE_DIR") or "").strip())
        has_b2_write = bool(
            os.environ.get("AWS_ACCESS_KEY_ID", "").strip()
            and (os.environ.get("VR_ALLOW_B2_WRITE") or "").strip() == "1"
        )
        return has_store or has_b2_write

    def uploader_live(self) -> bool:
        up_flag = (os.environ.get("VR_UPLOADER") or "").strip().lower()
        if up_flag not in ("1", "true", "yes", "on"):
            return False
        state = os.path.join(self.state_dir, "uploader.json")
        try:
            return time.time() - os.path.getmtime(state) <= 120.0
        except OSError:
            return False

    def rel_of(self, path: str) -> str:
        return os.path.relpath(os.path.abspath(path), self.root).replace("\\", "/")

    def enqueue_dir(self, local_dir: str, tag: str | None = None, shallow: bool = False) -> str | None:
        if not os.path.isdir(local_dir):
            return None
        task: dict = {
            "kind": "ckpt",
            "dir": self.rel_of(local_dir),
            "tag": tag or os.path.basename(os.path.normpath(local_dir)),
        }
        if shallow:
            task["shallow"] = True
        return _enqueue(task, state_dir=self.state_dir)

    def enqueue_file(self, rel: str) -> bool:
        if not self.enabled():
            return False
        if not os.path.exists(os.path.join(self.root, rel)):
            return False
        return bool(_enqueue({"kind": "file", "rel": rel}, state_dir=self.state_dir))

    def push(
        self,
        local_dir: str,
        tag: str | None = None,
        timeout_s: int | None = None,
        shallow: bool = False,
    ) -> bool:
        if not self.enabled():
            return False
        if not os.path.isdir(local_dir):
            return False
        t = tag or os.path.basename(os.path.normpath(local_dir))
        try:
            if self.uploader_live():
                if self.enqueue_dir(local_dir, t, shallow=shallow) is not None:
                    if not self._noted:
                        self._noted = True
                        print("[ckpt-push] 后台并行模式：逐 epoch 入队", flush=True)
                    return True
            tmo = timeout_s or int(os.environ.get("VR_CKPT_PUSH_TIMEOUT_S", "900"))
            from velarun.storage.sync import DualTrackSync, SyncConfig

            sync = DualTrackSync(SyncConfig(workdir=self.root, state_dir=self.state_dir))
            files = []
            if shallow:
                files = [
                    self.rel_of(os.path.join(local_dir, fn))
                    for fn in sorted(os.listdir(local_dir))
                    if os.path.isfile(os.path.join(local_dir, fn))
                ]
            else:
                for dp, dns, fns in os.walk(local_dir):
                    dns[:] = [x for x in dns if x != "__pycache__"]
                    for fn in fns:
                        files.append(self.rel_of(os.path.join(dp, fn)))
            if not files or not sync.store_configured(write=True):
                return False
            failed = sync.upload_files(
                sync.client(), sync.store_bucket(), files, sync.run_id(), latest=True, force=True, jobs=4
            )
            return failed == 0
        except Exception as exc:
            print(f"[ckpt-push] {t} 异常 {type(exc).__name__}: {exc}", flush=True)
            return False


_DEFAULT_PUSHER = CkptPusher()


def enabled() -> bool:
    return _DEFAULT_PUSHER.enabled()


def push(local_dir: str, tag: str | None = None, timeout_s: int | None = None, shallow: bool = False) -> bool:
    return _DEFAULT_PUSHER.push(local_dir, tag=tag, timeout_s=timeout_s, shallow=shallow)
