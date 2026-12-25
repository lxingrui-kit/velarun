#!/usr/bin/env python3
"""Dual-track artifact sync:
  - Small files (metrics JSON, logs, reports, perf profiles) -> Git repository
  - Large files (weights, checkpoints, > threshold) -> Local/Drive store (`VR_STORE_DIR`) or S3/B2

Supports two-phase `restore` (metadata <= `--max-size-kb` first, payload in background),
`TieredStoreClient` (Drive primary write + read-only S3/B2 fallback with auto-hydration),
multi-pod concurrent git push rebase/reset retry, and `vr-sync` CLI.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fnmatch
import glob
import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Callable

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]


DEFAULT_LARGE_EXTS: tuple[str, ...] = (".safetensors", ".pt", ".bin", ".pth", ".ckpt")
DEFAULT_WHITELIST_DIRS: tuple[str, ...] = ("results", "adapters", "artifacts", "logs/runner")


def _split_csv(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return default
    return tuple(x.strip().strip("/") for x in raw.split(",") if x.strip())


@dataclass
class SyncConfig:
    """Configuration for dual-track sync & restore."""

    workdir: str = ""
    namespace: str = ""
    shared_prefix: str = ""
    git_repo: str = ""
    store_dir: str = ""
    state_dir: str = ""
    whitelist_dirs: tuple[str, ...] = field(default_factory=lambda: DEFAULT_WHITELIST_DIRS)
    whitelist_files: tuple[str, ...] = ()
    large_exts: tuple[str, ...] = DEFAULT_LARGE_EXTS
    ckpt_prefixes: tuple[str, ...] = ("adapters/ckpt_",)
    github_max_mb: float = 10.0
    git_user: str = "velarun bot"
    git_email: str = "velarun@users.noreply.github.com"
    sync_env_file: str = ".sync_env"
    default_bucket: str = "vr-drive"
    weight_file: str = "adapter_model.safetensors"
    adopt_rel_fn: object | None = None
    exclude_path_fn: Callable[[str], bool] | None = None
    git_branch: str = ""
    partial_to_store: bool = True
    cross_run_dedup: bool = True
    anti_resurrection: bool = True

    def __post_init__(self) -> None:
        if not self.workdir:
            self.workdir = os.path.abspath(
                os.environ.get("VR_WORKDIR_REPO") or os.getcwd()
            )
        else:
            self.workdir = os.path.abspath(self.workdir)
        if not self.state_dir:
            self.state_dir = os.path.abspath(
                os.environ.get("VR_STATE_DIR")
                or os.path.join(self.workdir, "logs", "runner")
            )
        if not self.namespace:
            self.namespace = (os.environ.get("VR_NAMESPACE") or "default").strip().strip("/")
        if not self.shared_prefix:
            self.shared_prefix = (
                os.environ.get("VR_SHARED_PREFIX")
                or f"{self.namespace.split('/')[0]}/shared"
            ).strip("/")
        if not self.git_repo:
            self.git_repo = (os.environ.get("VR_GIT_REPO") or "").strip()
        if not self.store_dir:
            self.store_dir = (os.environ.get("VR_STORE_DIR") or "").strip()
        if os.environ.get("VR_WHITELIST_DIRS"):
            self.whitelist_dirs = _split_csv(os.environ.get("VR_WHITELIST_DIRS"), self.whitelist_dirs)
        if os.environ.get("VR_WHITELIST_FILES"):
            self.whitelist_files = _split_csv(os.environ.get("VR_WHITELIST_FILES"), self.whitelist_files)
        if os.environ.get("VR_LARGE_EXTS"):
            self.large_exts = tuple(
                x.strip().lower() for x in os.environ["VR_LARGE_EXTS"].split(",") if x.strip()
            )
        if os.environ.get("VR_CKPT_PREFIXES"):
            self.ckpt_prefixes = _split_csv(os.environ.get("VR_CKPT_PREFIXES"), self.ckpt_prefixes)
        if os.environ.get("SYNC_GITHUB_MAX_MB"):
            try:
                self.github_max_mb = float(os.environ["SYNC_GITHUB_MAX_MB"])
            except ValueError:
                pass
        if not self.git_branch:
            self.git_branch = (os.environ.get("VR_GIT_BRANCH") or "").strip()

    @property
    def b2_prefix(self) -> str:
        return self.namespace.strip("/")

    def set_namespace(self, ns: str | None) -> str:
        clean = (ns or "").strip().strip("/")
        if clean:
            self.namespace = clean
        return self.b2_prefix


# ------------------------------------------------------------------ Storage Clients
def _clean_endpoint(endpoint: str) -> str:
    ep = endpoint.strip()
    if not ep:
        return ep
    if "://" not in ep:
        ep = "https://" + ep
    from urllib.parse import urlsplit, urlunsplit

    sp = urlsplit(ep)
    if sp.path.strip("/") or sp.query or sp.fragment:
        print(
            f"[store] [warn] AWS_ENDPOINT_URL 不该带路径/查询串：{endpoint!r} → "
            f"只用 {sp.scheme}://{sp.netloc}",
            file=sys.stderr,
            flush=True,
        )
    return urlunsplit((sp.scheme, sp.netloc, "", "", ""))


class _BodyStream:
    """Minimal readable stream matching boto3 StreamingBody."""

    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    def read(self, amt: int | None = None) -> bytes:
        return self._buf.read() if amt is None else self._buf.read(amt)

    def close(self) -> None:
        self._buf.close()

    def __enter__(self) -> "_BodyStream":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class _DirPaginator:
    """Boto3-compatible `list_objects_v2` paginator."""

    def __init__(self, client) -> None:
        self._client = client

    def paginate(self, **kw):
        tok = kw.pop("ContinuationToken", None)
        while True:
            page = self._client.list_objects_v2(ContinuationToken=tok, **kw)
            yield page
            if not page.get("IsTruncated"):
                return
            tok = page.get("NextContinuationToken")


class DirStoreClient:
    """S3-compatible object store backed by a mounted directory (e.g. Google Drive)."""

    def __init__(self, root_dir: str) -> None:
        self.root = os.path.abspath(root_dir)
        self.write_target = self

    def _path(self, key: str) -> str:
        clean = posixpath.normpath(str(key).lstrip("/"))
        if clean.startswith("..") or os.path.isabs(clean):
            raise ValueError(f"非法对象键: {key!r}")
        parts = [p for p in clean.split("/") if p and p != "."]
        return os.path.join(self.root, *parts) if parts else self.root

    @staticmethod
    def _atomic_write_bytes(dst: str, data: bytes) -> None:
        parent = os.path.dirname(dst)
        os.makedirs(parent, exist_ok=True)
        tmp = os.path.join(
            parent, f".{os.path.basename(dst)}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        try:
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dst)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise

    @staticmethod
    def _atomic_copy_file(src: str, dst: str, *, compute_sha256: bool = False) -> str:
        parent = os.path.dirname(os.path.abspath(dst))
        os.makedirs(parent, exist_ok=True)
        tmp = os.path.join(
            parent, f".{os.path.basename(dst)}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        h = hashlib.sha256() if compute_sha256 else None
        try:
            st_src = os.stat(src)
            if h is not None:
                with open(src, "rb") as rfh, open(tmp, "wb") as wfh:
                    while True:
                        chunk = rfh.read(1 << 20)
                        if not chunk:
                            break
                        h.update(chunk)
                        wfh.write(chunk)
            else:
                shutil.copyfile(src, tmp)
            try:
                os.utime(tmp, ns=(st_src.st_atime_ns, st_src.st_mtime_ns))
            except OSError:
                pass
            os.replace(tmp, dst)
            return h.hexdigest() if h is not None else ""
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise

    @staticmethod
    def _sha256(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def upload_file(self, Filename: str, Bucket: str, Key: str) -> None:
        dst = self._path(Key)
        try:
            if os.path.isfile(dst):
                st_src = os.stat(Filename)
                st_dst = os.stat(dst)
                if st_dst.st_size == st_src.st_size:
                    if st_dst.st_mtime_ns == st_src.st_mtime_ns:
                        return
                    # Avoid reading multi-GB files back over FUSE when only mtime differs
                    if st_src.st_size <= (64 * 1024 * 1024) and self._sha256(dst) == self._sha256(Filename):
                        return
        except OSError:
            pass
        self._atomic_copy_file(Filename, dst)

    def upload_file_and_sha256(self, Filename: str, Bucket: str, Key: str) -> str:
        """Upload `Filename` to `Key` and return its SHA-256 without reading multi-GB files twice."""
        dst = self._path(Key)
        try:
            if os.path.isfile(dst):
                st_src = os.stat(Filename)
                st_dst = os.stat(dst)
                if st_dst.st_size == st_src.st_size:
                    if st_dst.st_mtime_ns == st_src.st_mtime_ns:
                        return self._sha256(Filename) if st_src.st_size <= (64 * 1024 * 1024) else ""
                    if st_src.st_size <= (64 * 1024 * 1024):
                        src_sha = self._sha256(Filename)
                        if self._sha256(dst) == src_sha:
                            return src_sha
        except OSError:
            pass
        return self._atomic_copy_file(Filename, dst, compute_sha256=True)

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
        src = self._path(Key)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"存储缺少对象: {Key}")
        self._atomic_copy_file(src, Filename)

    def put_object(self, Bucket: str, Key: str, Body, ContentType: str | None = None) -> None:
        raw = Body.encode("utf-8") if isinstance(Body, str) else bytes(Body)
        self._atomic_write_bytes(self._path(Key), raw)

    def get_object(self, Bucket: str, Key: str) -> dict:
        src = self._path(Key)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"存储缺少对象: {Key}")
        with open(src, "rb") as f:
            data = f.read()
        return {"Body": _BodyStream(data), "ContentLength": len(data)}

    def head_object(self, Bucket: str, Key: str) -> dict:
        src = self._path(Key)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"存储缺少对象: {Key}")
        return {"ContentLength": os.path.getsize(src)}

    def list_objects_v2(
        self, Bucket: str, Prefix: str = "", ContinuationToken=None, MaxKeys: int = 1000
    ) -> dict:
        pref = str(Prefix or "").lstrip("/")
        if not pref:
            start_dir = self.root
        elif pref.endswith("/"):
            start_dir = self._path(pref.rstrip("/"))
        else:
            parent = posixpath.dirname(pref)
            start_dir = self._path(parent) if parent else self.root
        items = []
        if os.path.isdir(start_dir):
            for dirpath, _dirnames, filenames in os.walk(start_dir):
                for fn in filenames:
                    if ".tmp." in fn:
                        continue
                    full = os.path.join(dirpath, fn)
                    rel_key = os.path.relpath(full, self.root).replace("\\", "/")
                    if not pref or rel_key.startswith(pref):
                        try:
                            items.append({"Key": rel_key, "Size": os.path.getsize(full)})
                        except OSError:
                            continue
        items.sort(key=lambda o: o["Key"])
        start = int(ContinuationToken or 0)
        end = start + int(MaxKeys or 1000)
        out: dict = {"Contents": items[start:end], "IsTruncated": end < len(items)}
        if end < len(items):
            out["NextContinuationToken"] = str(end)
        return out

    def get_paginator(self, op: str):
        if op != "list_objects_v2":
            raise ValueError(f"不支持的分页器: {op}")
        return _DirPaginator(self)

    def list_object_versions(self, Bucket: str, Prefix: str = "") -> dict:
        objs = []
        for page in self.get_paginator("list_objects_v2").paginate(Bucket=Bucket, Prefix=Prefix):
            objs.extend(page.get("Contents", []))
        return {
            "Versions": [
                {"Key": o["Key"], "VersionId": "local", "Size": o["Size"]} for o in objs
            ],
            "DeleteMarkers": [],
            "IsTruncated": False,
        }

    def delete_objects(self, Bucket: str, Delete: dict) -> dict:
        errs = []
        for obj in (Delete or {}).get("Objects", []):
            key = obj.get("Key", "")
            p = self._path(key)
            try:
                if os.path.exists(p):
                    os.remove(p)
                    cur = os.path.dirname(p)
                    while cur and os.path.abspath(cur) != self.root:
                        try:
                            os.rmdir(cur)
                        except OSError:
                            break
                        cur = os.path.dirname(cur)
            except OSError as exc:
                errs.append({"Key": key, "Message": str(exc)})
        return {"Errors": errs}


class ReadOnlyB2Client:
    """Wrap an S3 client blocking all writes/deletes so historical B2 acts as read-only fallback."""

    def __init__(self, s3_client) -> None:
        self._s3 = s3_client
        self.write_target = self

    def download_file(self, Bucket: str, Key: str, Filename: str):
        return self._s3.download_file(Bucket, Key, Filename)

    def get_object(self, **kw):
        return self._s3.get_object(**kw)

    def head_object(self, **kw):
        return self._s3.head_object(**kw)

    def list_objects_v2(self, **kw):
        return self._s3.list_objects_v2(**kw)

    def get_paginator(self, op: str):
        return self._s3.get_paginator(op)

    def list_object_versions(self, **kw):
        return self._s3.list_object_versions(**kw)

    def upload_file(self, *a, **kw):
        raise PermissionError("B2 已冻结为只读回源：新数据须写入持久化目录存储")

    def put_object(self, *a, **kw):
        raise PermissionError("B2 已冻结为只读回源：新数据须写入持久化目录存储")

    def delete_objects(self, *a, **kw):
        raise PermissionError("B2 已冻结为只读回源：拒绝删除历史桶对象")


class TieredStoreClient:
    """Primary directory store (writes) + read-only S3/B2 fallback (auto-hydrating on read)."""

    def __init__(self, primary: DirStoreClient, fallback=None, *, prefix: str = "default") -> None:
        self.primary = primary
        self.fallback = fallback
        self.write_target = primary
        self.prefix = prefix.strip("/")
        self._lock = threading.Lock()
        self.hydrated_keys: set[str] = set()

    @staticmethod
    def _hydrate_on() -> bool:
        return (os.environ.get("VR_HYDRATE_DRIVE") or "1") != "0"

    def _key(self, rel: str, rid: str | None) -> str:
        return f"{self.prefix}/runs/{rid}/{rel}" if rid else f"{self.prefix}/latest/{rel}"

    def upload_file(self, Filename: str, Bucket: str, Key: str):
        return self.primary.upload_file(Filename, Bucket, Key)

    def put_object(self, **kw):
        return self.primary.put_object(**kw)

    def delete_objects(self, **kw):
        return self.primary.delete_objects(**kw)

    def head_object(self, Bucket: str, Key: str):
        try:
            return self.primary.head_object(Bucket=Bucket, Key=Key)
        except Exception:
            if not self.fallback:
                raise
            return self.fallback.head_object(Bucket=Bucket, Key=Key)

    def get_object(self, Bucket: str, Key: str):
        try:
            return self.primary.get_object(Bucket=Bucket, Key=Key)
        except Exception:
            if not self.fallback:
                raise
            resp = self.fallback.get_object(Bucket=Bucket, Key=Key)
            data = resp["Body"].read()
            if self._hydrate_on() and not Key.endswith("/latest.json"):
                try:
                    self.primary.put_object(Bucket=Bucket, Key=Key, Body=data)
                    with self._lock:
                        self.hydrated_keys.add(Key)
                except Exception as exc:
                    print(f"[drive] 回填缓存失败 {Key}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return {"Body": _BodyStream(data), "ContentLength": len(data)}

    def download_file(self, Bucket: str, Key: str, Filename: str):
        try:
            return self.primary.download_file(Bucket, Key, Filename)
        except Exception:
            if not self.fallback:
                raise
            self.fallback.download_file(Bucket, Key, Filename)
            if self._hydrate_on():
                try:
                    self.primary.upload_file(Filename, Bucket, Key)
                    with self._lock:
                        self.hydrated_keys.add(Key)
                except Exception as exc:
                    print(f"[drive] 回填失败 {Key}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def list_objects_v2(self, Bucket: str, Prefix: str = "", ContinuationToken=None, MaxKeys: int = 1000):
        merged = {}
        if self.fallback:
            try:
                for page in self.fallback.get_paginator("list_objects_v2").paginate(Bucket=Bucket, Prefix=Prefix):
                    for o in page.get("Contents", []):
                        merged[o["Key"]] = o["Size"]
            except Exception as exc:
                print(f"[drive] 回源列举跳过（仅看主存储）: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        for page in self.primary.get_paginator("list_objects_v2").paginate(Bucket=Bucket, Prefix=Prefix):
            for o in page.get("Contents", []):
                merged[o["Key"]] = o["Size"]
        items = [{"Key": k, "Size": merged[k]} for k in sorted(merged)]
        start = int(ContinuationToken or 0)
        end = start + int(MaxKeys or 1000)
        out: dict = {"Contents": items[start:end], "IsTruncated": end < len(items)}
        if end < len(items):
            out["NextContinuationToken"] = str(end)
        return out

    def get_paginator(self, op: str):
        if op != "list_objects_v2":
            raise ValueError(f"不支持的分页器: {op}")
        return _DirPaginator(self)

    def list_object_versions(self, **kw):
        return self.primary.list_object_versions(**kw)

    def read_merged_manifest(self, bucket: str, manifest_key: str) -> dict | None:
        def _read_raw(cli):
            try:
                body = cli.get_object(Bucket=bucket, Key=manifest_key)["Body"].read()
                files = json.loads(body).get("files") or {}
                return {k: v for k, v in files.items() if isinstance(v, dict)}
            except Exception:
                return None

        fb_m = _read_raw(self.fallback) if self.fallback else None
        pri_m = _read_raw(self.primary)
        if fb_m is None and pri_m is None:
            return None
        fb_dict = fb_m or {}
        pri_dict = dict(pri_m or {})

        def _tag_of(rel: str) -> str | None:
            if not rel.startswith("adapters/"):
                return None
            parts = rel.split("/")
            return parts[1] if len(parts) >= 3 and parts[1] else None

        fb_by_tag: dict[str, set[str]] = {}
        pri_by_tag: dict[str, set[str]] = {}
        for rel in fb_dict:
            t = _tag_of(rel)
            if t:
                fb_by_tag.setdefault(t, set()).add(rel)
        for rel in pri_dict:
            t = _tag_of(rel)
            if t:
                pri_by_tag.setdefault(t, set()).add(rel)

        def _max_run(m: dict, rels: set[str]) -> str:
            return max((str((m.get(r) or {}).get("run") or "") for r in rels), default="")

        def _meta_size(m: dict, tag: str) -> int:
            return sum(
                int((m.get(mr) or {}).get("size") or 0)
                for mr in (f"adapters/{tag}/ckpt_meta.json", f"adapters/{tag}/best/ckpt_meta.json")
                if isinstance(m.get(mr), dict)
            )

        newer_fb_rels: set[str] = set()
        pri_dirty = False
        for tag, fb_rels in fb_by_tag.items():
            pri_rels = pri_by_tag.get(tag, set())
            fb_max_run = _max_run(fb_dict, fb_rels)
            pri_max_run = _max_run(pri_dict, pri_rels)
            is_newer = fb_max_run > pri_max_run or (
                fb_max_run == pri_max_run
                and (bool(fb_rels - pri_rels) or _meta_size(fb_dict, tag) > _meta_size(pri_dict, tag))
            )
            if not is_newer:
                continue
            newer_fb_rels.update(fb_rels)
            meta_rels = (f"adapters/{tag}/ckpt_meta.json", f"adapters/{tag}/best/ckpt_meta.json")
            if pri_rels and any(pri_dict.get(mr) != fb_dict.get(mr) for mr in meta_rels if mr in fb_dict):
                stale_rels = [r for r in pri_rels if "/epochs/" not in r]
                if stale_rels:
                    del_objs = [
                        {"Key": self._key(r, (pri_dict.get(r) or {}).get("run"))}
                        for r in stale_rels
                    ]
                    self.primary.delete_objects(
                        Bucket=bucket, Delete={"Objects": del_objs, "Quiet": True}
                    )
                    for r in stale_rels:
                        pri_dict.pop(r, None)
                    pri_dirty = True

        if pri_dirty:
            payload = json.dumps(
                {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": pri_dict},
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
            self.primary.put_object(Bucket=bucket, Key=manifest_key, Body=payload, ContentType="application/json")

        merged = dict(fb_dict)
        merged.update(pri_dict)
        for rel in newer_fb_rels:
            merged[rel] = fb_dict[rel]
        return merged


# ------------------------------------------------------------------ Locking
_MANIFEST_GUARD = threading.Lock()
_MANIFEST_RLOCKS: dict[str, threading.RLock] = {}
_MANIFEST_DEPTHS: dict[str, int] = {}
_MANIFEST_FDS: dict[str, object] = {}


@contextlib.contextmanager
def _manifest_lock(client):
    wclient = getattr(client, "write_target", client)
    root = getattr(wclient, "root", None)
    key = os.path.abspath(root) if root else "__remote__"
    with _MANIFEST_GUARD:
        rlock = _MANIFEST_RLOCKS.setdefault(key, threading.RLock())
    rlock.acquire()
    fd = None
    try:
        depth = _MANIFEST_DEPTHS.get(key, 0)
        _MANIFEST_DEPTHS[key] = depth + 1
        if depth == 0 and root and _fcntl is not None:
            try:
                lock_path = os.path.join(
                    tempfile.gettempdir(),
                    f"vr_manifest_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:16]}.lock",
                )
                fd = open(lock_path, "a+")
                _fcntl.flock(fd.fileno(), _fcntl.LOCK_EX)
                _MANIFEST_FDS[key] = fd
            except OSError:
                if fd is not None:
                    try:
                        fd.close()
                    except OSError:
                        pass
                    fd = None
        yield
    finally:
        new_depth = _MANIFEST_DEPTHS.get(key, 1) - 1
        if new_depth <= 0:
            _MANIFEST_DEPTHS.pop(key, None)
            held = _MANIFEST_FDS.pop(key, None)
            if held is not None:
                try:
                    if _fcntl is not None:
                        _fcntl.flock(held.fileno(), _fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    held.close()
                except OSError:
                    pass
        else:
            _MANIFEST_DEPTHS[key] = new_depth
        rlock.release()


def plan_purge(items, runs, weights_only: bool = True, weight_exts: tuple[str, ...] = DEFAULT_LARGE_EXTS):
    """Pure function planning object deletions: returns (targets, total_bytes, kept_count)."""
    targets, nbytes, kept = [], 0, 0
    for rid, rel, vid, size, marker in items:
        hit = rid in runs and (
            not weights_only or marker or rel.lower().endswith(weight_exts)
        )
        if not hit:
            kept += 1
            continue
        targets.append((rid, rel, vid))
        nbytes += size
    return targets, nbytes, kept


_PUSH_DENY_BASENAMES = frozenset({".notify_env", ".colab_env", ".vr_colab_env", ".restore.pid"})
_GIT_LOCK_PAT = ("index.lock", "cannot lock ref", "Unable to create")


class DualTrackSync:
    """Parameterized dual-track sync (Git for small files, Store/S3 for large files)."""

    def __init__(self, config: SyncConfig | None = None, *, client=None) -> None:
        self.cfg = config or SyncConfig()
        self._injected_client = client
        self._local_env_cache: dict[str, str] | None = None

    @property
    def root(self) -> str:
        return self.cfg.workdir

    def _local_env(self) -> dict[str, str]:
        if self._local_env_cache is None:
            self._local_env_cache = {}
            path = (
                os.environ.get("VR_SYNC_ENV", "").strip()
                or os.path.join(self.root, self.cfg.sync_env_file)
            )
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    for ln in fh:
                        ln = ln.strip()
                        if not ln or ln.startswith("#") or "=" not in ln:
                            continue
                        key, _, val = ln.partition("=")
                        self._local_env_cache[key.strip()] = val.strip().strip('"').strip("'")
            except FileNotFoundError:
                pass
            except Exception as exc:
                print(f"[env] 读 {path} 失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return self._local_env_cache

    def env(self, name: str, default: str | None = None, required: bool = False) -> str | None:
        val = self._local_env().get(name, "").strip() or os.environ.get(name, "").strip() or default
        if required and not val:
            raise SystemExit(f"缺少环境变量 {name}")
        return val

    def store_dir(self) -> str:
        return (self.cfg.store_dir or self.env("VR_STORE_DIR", "") or "").strip()

    def b2_read_configured(self) -> bool:
        return bool(
            self.env("B2_BUCKET", "")
            and self.env("AWS_ACCESS_KEY_ID", "")
            and self.env("AWS_SECRET_ACCESS_KEY", "")
        )

    def b2_write_allowed(self) -> bool:
        flag = self.env("VR_ALLOW_B2_WRITE", "") or ""
        return not self.store_dir() and flag == "1" and self.b2_read_configured()

    def store_configured(self, write: bool = False) -> bool:
        if self._injected_client is not None:
            return True
        if self.store_dir():
            return True
        return self.b2_write_allowed() if write else self.b2_read_configured()

    def store_bucket(self) -> str:
        if self.store_dir() or self._injected_client is not None:
            return self.env("B2_BUCKET", "") or self.cfg.default_bucket
        return self.env("B2_BUCKET", required=True) or self.cfg.default_bucket

    def run_id(self) -> str:
        return (
            os.environ.get("VR_RUN_ID", "").strip()
            or "run-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        )

    def b2_key(self, rel: str, rid: str | None) -> str:
        if rid == "shared":
            return f"{self.cfg.shared_prefix}/{rel}"
        return (
            f"{self.cfg.b2_prefix}/runs/{rid}/{rel}"
            if rid
            else f"{self.cfg.b2_prefix}/latest/{rel}"
        )

    def manifest_key(self) -> str:
        return f"{self.cfg.b2_prefix}/latest.json"

    def _raw_b2_client(self):
        os.environ.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required")
        os.environ.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "when_required")
        import boto3  # type: ignore[import-not-found]
        from botocore.config import Config  # type: ignore[import-not-found]

        region = self.env("AWS_DEFAULT_REGION", "auto")
        endpoint = _clean_endpoint(os.environ.get("AWS_ENDPOINT_URL", ""))
        cfg_kwargs = {"retries": {"max_attempts": 5, "mode": "standard"}}
        try:
            cfg = Config(
                **cfg_kwargs,
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            )
        except TypeError:
            cfg = Config(**cfg_kwargs)
        kwargs: dict = {"region_name": region, "config": cfg}
        if endpoint:
            kwargs["endpoint_url"] = endpoint
        if os.environ.get("AWS_ACCESS_KEY_ID"):
            kwargs["aws_access_key_id"] = os.environ["AWS_ACCESS_KEY_ID"]
            kwargs["aws_secret_access_key"] = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
        return boto3.client("s3", **kwargs)

    def client(self):
        if self._injected_client is not None:
            return self._injected_client
        sdir = self.store_dir()
        if sdir:
            pri = DirStoreClient(sdir)
            fb_flag = self.env("VR_B2_FALLBACK", "1")
            use_fb = self.b2_read_configured() and fb_flag != "0"
            if use_fb:
                fb = ReadOnlyB2Client(self._raw_b2_client())
                return TieredStoreClient(pri, fb, prefix=self.cfg.b2_prefix)
            return pri
        raw = self._raw_b2_client()
        return raw if self.b2_write_allowed() else ReadOnlyB2Client(raw)

    def sync_jobs(self, default: int = 8) -> int:
        raw = os.environ.get("VR_SYNC_JOBS")
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
        return default

    def _is_excluded(self, relpath: str) -> bool:
        fn = self.cfg.exclude_path_fn
        if fn is None:
            return False
        try:
            return bool(fn(relpath))
        except Exception:
            return False

    def walk_artifacts(self, *, only_run_id: str | None = None) -> list[str]:
        out: list[str] = []
        rid_filter = str(only_run_id or "").strip()
        if rid_filter:
            log_rel = os.path.relpath(self.cfg.state_dir, self.root).replace("\\", "/") if os.path.isabs(self.cfg.state_dir) else self.cfg.state_dir
            scoped_dirs = [
                f"results/{rid_filter}",
                f"{log_rel}/{rid_filter}",
            ]
            for d in scoped_dirs:
                base = os.path.join(self.root, d)
                if not os.path.isdir(base):
                    continue
                for dirpath, dirnames, filenames in os.walk(base):
                    dirnames[:] = [x for x in dirnames if x not in (".git", "__pycache__", ".upq", ".utq")]
                    for fn in filenames:
                        rel = os.path.relpath(os.path.join(dirpath, fn), self.root).replace("\\", "/")
                        if not self._is_excluded(rel):
                            out.append(rel)
            # Include top-level registries / run summaries in results/
            res_root = os.path.join(self.root, "results")
            if os.path.isdir(res_root):
                for fn in sorted(os.listdir(res_root)):
                    if fn.endswith("_RUN_REGISTRY.md") or fn.startswith("run_summary_"):
                        p = os.path.join(res_root, fn)
                        if os.path.isfile(p):
                            rel = f"results/{fn}"
                            if rel not in out and not self._is_excluded(rel):
                                out.append(rel)
            return sorted(set(out))

        for d in self.cfg.whitelist_dirs:
            base = os.path.join(self.root, d)
            if not os.path.isdir(base):
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [x for x in dirnames if x not in (".git", "__pycache__", ".upq", ".utq")]
                for fn in filenames:
                    rel = os.path.relpath(os.path.join(dirpath, fn), self.root).replace("\\", "/")
                    if not self._is_excluded(rel):
                        out.append(rel)
        for rel in self.cfg.whitelist_files:
            if os.path.exists(os.path.join(self.root, rel)) and rel not in out and not self._is_excluded(rel):
                out.append(rel)
        return sorted(out)

    def classify(self, relpath: str) -> tuple[str, str]:
        size = os.path.getsize(os.path.join(self.root, relpath))
        max_mb = float(os.environ.get("SYNC_GITHUB_MAX_MB", str(self.cfg.github_max_mb)))
        low = relpath.lower()
        if relpath in self.cfg.whitelist_files:
            return "b2", f"共享/派生大资产 {size / 1e6:.1f}MB"
        if self.cfg.partial_to_store and (low.endswith(".partial.jsonl") or low.endswith(".partial.json")):
            return "b2", f"断点中间文件 {size / 1e3:.0f}KB"
        if any(relpath.startswith(p) for p in self.cfg.ckpt_prefixes):
            return "b2", "断点目录（持久化至主存储）"
        if low.endswith(self.cfg.large_exts):
            return "b2", f"权重类 {size / 1e6:.1f}MB"
        if size > max_mb * 1024**2:
            return "b2", f"{size / 1e6:.1f}MB > {max_mb}MB"
        return "git", f"{size / 1e3:.0f}KB"

    # -------------------------------------------------------------- Git helpers
    @staticmethod
    def _scrub(text: str) -> str:
        token = os.environ.get("GITHUB_TOKEN", "")
        return text.replace(token, "***") if token else text

    def _repo_git_processes_alive(self) -> bool | None:
        """Return True if a live `git` process in `/proc` operates on `self.root`, False if verified none, None if unknown."""
        if not os.path.isdir("/proc"):
            return None
        repo_real = os.path.realpath(self.root)
        me = os.getpid()
        try:
            for ent in os.listdir("/proc"):
                if not ent.isdigit():
                    continue
                pid = int(ent)
                if pid == me:
                    continue
                try:
                    with open(f"/proc/{pid}/comm", encoding="utf-8", errors="ignore") as f:
                        comm = f.read().strip()
                    if comm != "git":
                        continue
                    cwd_p = os.path.realpath(f"/proc/{pid}/cwd")
                    if cwd_p == repo_real or cwd_p.startswith(repo_real + os.sep):
                        return True
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        cmd = f.read().decode("utf-8", errors="ignore")
                    if repo_real in cmd:
                        return True
                except OSError:
                    continue
        except OSError:
            return None
        return False

    def clear_stale_git_locks(self, *, max_age_s: float = 60.0, extra_stderr: str = "") -> list[str]:
        """Remove orphan `.git/*.lock` files verified dead via `/proc` (or aged past `max_age_s`)."""
        git_dir = os.path.join(self.root, ".git")
        if not os.path.isdir(git_dir):
            return []
        cands: set[str] = {os.path.join(git_dir, "index.lock")}
        for m in re.finditer(r"['\"]?([^\s'\":]+\.lock)['\"]?", extra_stderr or ""):
            p = m.group(1)
            full = p if os.path.isabs(p) else os.path.join(self.root, p)
            if os.path.realpath(full).startswith(os.path.realpath(git_dir)):
                cands.add(full)
        existing_locks = [p for p in sorted(cands) if os.path.isfile(p)]
        if not existing_locks:
            return []
        no_live_git = self._repo_git_processes_alive() is False
        removed: list[str] = []
        now = time.time()
        for lock_file in existing_locks:
            try:
                if not os.path.isfile(lock_file):
                    continue
                age = now - os.path.getmtime(lock_file)
                if not no_live_git and age < float(max_age_s):
                    continue
                os.remove(lock_file)
                removed.append(lock_file)
                print(
                    f"[git] removed stale lock {os.path.relpath(lock_file, self.root)} "
                    f"(age={age:.0f}s, proc_verified={no_live_git})",
                    flush=True,
                )
            except OSError:
                continue
        return removed

    def _clean_orphan_index_lock(self, max_age_s: float = 60.0) -> bool:
        return bool(self.clear_stale_git_locks(max_age_s=max_age_s))

    @contextlib.contextmanager
    def _git_push_lock(self):
        lock_path = os.path.join(
            tempfile.gettempdir(),
            f"vr_git_push_{hashlib.sha1(os.path.abspath(self.root).encode('utf-8')).hexdigest()[:16]}.lock",
        )
        fd = None
        try:
            fd = open(lock_path, "a+", encoding="utf-8")
            if _fcntl is not None:
                _fcntl.flock(fd.fileno(), _fcntl.LOCK_EX)
            yield
        finally:
            if fd is not None:
                try:
                    if _fcntl is not None:
                        _fcntl.flock(fd.fileno(), _fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    fd.close()
                except OSError:
                    pass

    def git(self, *args: str, check: bool = True, timeout: int = 300):
        self._clean_orphan_index_lock()
        r = None
        for attempt in range(4):
            r = subprocess.run(
                ["git", *args],
                cwd=self.root,
                text=True,
                capture_output=True,
                timeout=timeout,
            )
            if r.returncode == 0:
                break
            if attempt < 3 and any(p in (r.stderr or "") for p in _GIT_LOCK_PAT):
                self.clear_stale_git_locks(max_age_s=10.0, extra_stderr=r.stderr or "")
                time.sleep(0.7 * (attempt + 1))
                continue
            break
        assert r is not None
        if check and r.returncode != 0:
            summary = (
                " ".join(args[:4]) + f" ... [{len(args) - 6} omitted] " + " ".join(args[-2:])
                if len(args) > 10
                else " ".join(args)
            )
            raise RuntimeError(f"git {summary} 失败: {self._scrub(r.stderr.strip())}")
        return r

    def ensure_git_identity(self) -> None:
        if not self.git("config", "user.email", check=False).stdout.strip():
            self.git("config", "user.email", self.env("VR_GIT_EMAIL", self.cfg.git_email) or self.cfg.git_email)
        if not self.git("config", "user.name", check=False).stdout.strip():
            self.git("config", "user.name", self.env("VR_GIT_USER", self.cfg.git_user) or self.cfg.git_user)

    def ensure_git_remote(self) -> None:
        r = self.git("remote", "get-url", "origin", check=False)
        if r.returncode == 0 and r.stdout.strip():
            return
        token = self.env("GITHUB_TOKEN", required=True)
        repo = self.cfg.git_repo or self.env("VR_GIT_REPO", required=True)
        self.git("remote", "add", "origin", f"https://x-access-token:{token}@github.com/{repo}.git")

    def _pushable(self, files: list[str]) -> list[str]:
        out: list[str] = []
        for f in files:
            f_norm = str(f).replace("\\", "/")
            if "/.upq/" in f_norm or "/.utq/" in f_norm:
                continue
            if self._is_excluded(f_norm):
                continue
            base = os.path.basename(f_norm)
            if base in _PUSH_DENY_BASENAMES or base.startswith(".notify") or base.endswith(".pid"):
                continue
            if not os.path.exists(os.path.join(self.root, f)):
                continue
            out.append(f)
        return out

    def _git_branch(self) -> str:
        env_br = os.environ.get("VR_GIT_BRANCH", "").strip() or self.cfg.git_branch
        if env_br:
            return env_br
        r = self.git("symbolic-ref", "--quiet", "--short", "HEAD", check=False)
        return (r.stdout or "").strip()

    def _reattach(self, branch: str) -> None:
        self.git("symbolic-ref", "HEAD", f"refs/heads/{branch}", check=False)

    def _salvage_worktree(self) -> str:
        """Tar uncommitted files under whitelist dirs before destructive git checkout/reset."""
        dirty = self.git("status", "--porcelain", "--", *self.cfg.whitelist_dirs, check=False).stdout or ""
        rels: list[str] = []
        for ln in dirty.splitlines():
            if len(ln) < 4:
                continue
            rel = ln[3:].strip().strip('"').replace("\\", "/")
            if " -> " in rel:
                rel = rel.split(" -> ", 1)[1].strip('"')
            if os.path.isfile(os.path.join(self.root, rel)):
                rels.append(rel)
        if not rels:
            return ""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        try:
            out_dir = self._volume_dir("git-fallback")
        except OSError:
            out_dir = os.path.join(tempfile.gettempdir(), "vr-git-fallback")
            os.makedirs(out_dir, exist_ok=True)
        tar_p = os.path.join(out_dir, f"boot-{stamp}.tar.gz")
        try:
            with tarfile.open(tar_p, "w:gz") as tf:
                for rel in rels:
                    tf.add(os.path.join(self.root, rel), arcname=rel)
            print(f"[git] preflight salvaged {len(rels)} dirty file(s) -> {tar_p}", flush=True)
            return tar_p
        except OSError:
            return ""

    def _resolve_origin_url(self) -> str:
        r = self.git("remote", "get-url", "origin", check=False)
        url = (r.stdout or "").strip() if r.returncode == 0 else ""
        if url:
            return url
        token = self.env("GITHUB_TOKEN")
        repo = self.cfg.git_repo or self.env("VR_GIT_REPO")
        if repo and token:
            return f"https://x-access-token:{token}@github.com/{repo}.git"
        if repo:
            return f"https://github.com/{repo}.git"
        return ""

    def _emergency_git_push(self, files: list[str], rid: str, branch: str, msg: str) -> str:
        """Isolated `/tmp` shallow-clone emergency push when main worktree is wedged; returns pushed ref or ''."""
        url = self._resolve_origin_url()
        if not url or not files:
            return ""
        scoped = files
        if len(scoped) > 100 and rid:
            cur_only = [f for f in scoped if f"/{rid}/" in f"/{f}"]
            if cur_only:
                scoped = cur_only
        td = tempfile.mkdtemp(prefix="vr_emerg_")
        try:
            cl = subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", branch, url, td],
                text=True,
                capture_output=True,
                timeout=300,
                check=False,
            )
            if cl.returncode != 0:
                cl = subprocess.run(
                    ["git", "clone", "--depth", "1", url, td],
                    text=True,
                    capture_output=True,
                    timeout=300,
                    check=False,
                )
            if cl.returncode != 0:
                return ""
            subprocess.run(["git", "-C", td, "config", "user.email", self.cfg.git_email], check=False)
            subprocess.run(["git", "-C", td, "config", "user.name", self.cfg.git_user], check=False)
            copied: list[str] = []
            for rel in scoped:
                src = os.path.join(self.root, rel)
                if not os.path.isfile(src):
                    continue
                dst = os.path.join(td, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(rel)
            if not copied:
                return ""
            subprocess.run(["git", "-C", td, "add", "-f", "--", *copied], check=False)
            if not (subprocess.run(["git", "-C", td, "diff", "--cached", "--name-only"], text=True, capture_output=True, check=False).stdout or "").strip():
                return branch
            if subprocess.run(["git", "-C", td, "commit", "-m", msg], check=False).returncode != 0:
                return ""
            if subprocess.run(["git", "-C", td, "push", "origin", f"HEAD:refs/heads/{branch}"], timeout=300, check=False).returncode == 0:
                return branch
            stamp = datetime.now(timezone.utc).strftime("%H%M%S")
            safe_rid = re.sub(r"[^A-Za-z0-9._-]+", "-", rid or "run")
            sref = f"salvage/{safe_rid}-{stamp}"
            if subprocess.run(["git", "-C", td, "push", "origin", f"HEAD:refs/heads/{sref}"], timeout=300, check=False).returncode == 0:
                return sref
            return ""
        except Exception:
            return ""
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def _volume_dir(self, name: str) -> str:
        base = (
            self.store_dir()
            or os.environ.get("VR_WORKDIR")
            or os.path.dirname(self.root)
            or self.root
        )
        d = os.path.join(base, name)
        os.makedirs(d, exist_ok=True)
        return d

    def git_fallback(self, files: list[str], rid: str) -> str:
        files = self._pushable(files)
        if not files:
            return ""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        try:
            out_dir = self._volume_dir("git-fallback")
        except OSError:
            out_dir = os.path.join(tempfile.gettempdir(), "vr-git-fallback")
            os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{rid or 'run'}-{stamp}.tar.gz")
        try:
            with tarfile.open(path, "w:gz") as tf:
                for rel in files:
                    tf.add(os.path.join(self.root, rel), arcname=rel)
        except OSError:
            tmp_dir = os.path.join(tempfile.gettempdir(), "vr-git-fallback")
            os.makedirs(tmp_dir, exist_ok=True)
            path = os.path.join(tmp_dir, f"{rid or 'run'}-{stamp}.tar.gz")
            with tarfile.open(path, "w:gz") as tf:
                for rel in files:
                    tf.add(os.path.join(self.root, rel), arcname=rel)
        print(f"[git] 兜底快照 {len(files)} 个文件 → {path}", flush=True)
        if self.store_configured(write=True):
            try:
                cli = self.client()
                wcli = getattr(cli, "write_target", cli)
                bucket = self.store_bucket()
                key = f"{self.cfg.b2_prefix}/git-fallback/{rid or 'run'}/{os.path.basename(path)}"
                wcli.upload_file(path, bucket, key)
            except Exception as exc:
                print(f"[git] 对象存储兜底失败：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        rclone_rem = os.environ.get("VR_RCLONE_REMOTE", "").strip()
        if rclone_rem and shutil.which("rclone"):
            dest = f"{rclone_rem.rstrip('/')}/git-fallback/{rid or 'run'}/{os.path.basename(path)}"
            subprocess.run(["rclone", "copyto", path, dest], check=False, timeout=300)
        return path

    def git_preflight(self) -> int:
        self.ensure_git_identity()
        self.ensure_git_remote()
        branch = self._git_branch() or "main"
        self.git("rebase", "--abort", check=False)
        cur_branch = (self.git("symbolic-ref", "--quiet", "--short", "HEAD", check=False).stdout or "").strip()
        if not cur_branch:
            self._reattach(branch)
        r = self.git("fetch", "origin", branch, check=False, timeout=600)
        if r.returncode != 0:
            return 1
        if cur_branch and cur_branch != branch:
            self._salvage_worktree()
            self.git("checkout", "-B", branch, f"origin/{branch}", check=False)
            print(f"[git] preflight switched to origin/{branch}", flush=True)
            return 0
        ahead = int((self.git("rev-list", "--count", f"origin/{branch}..HEAD", check=False).stdout or "0").strip() or 0)
        behind = int((self.git("rev-list", "--count", f"HEAD..origin/{branch}", check=False).stdout or "0").strip() or 0)
        if not (ahead or behind):
            return 0
        if ahead:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            ref = f"salvage/{stamp}"
            self.git("branch", "-f", ref, "HEAD", check=False)
            safe_br = branch.replace("/", "_")
            bundle = os.path.join(self._volume_dir("git-salvage"), f"{stamp}-{safe_br}.bundle")
            self.git("bundle", "create", bundle, "--all", check=False, timeout=600)
            rb = self.git("rebase", f"origin/{branch}", check=False, timeout=600)
            if rb.returncode == 0:
                return 0
            self.git("rebase", "--abort", check=False)
        self._salvage_worktree()
        self.git("reset", "--hard", f"origin/{branch}", check=False)
        return 0

    def _has_staged_or_target_changes(self, files: list[str]) -> bool:
        if len(files) > 200:
            return bool((self.git("diff", "--cached", "--name-only", check=False).stdout or "").strip())
        return bool((self.git("status", "--porcelain", "--", *files, check=False).stdout or "").strip())

    def _write_salvage_stamp(self, ref: str) -> None:
        stamp_p = os.environ.get("VR_GIT_SALVAGE_STAMP", "").strip()
        if stamp_p:
            try:
                with open(stamp_p, "w", encoding="utf-8") as fh:
                    fh.write(f"{ref}\n")
            except OSError:
                pass

    def git_push(self, files: list[str], rid: str, stage: str | None = None, tag: str = "") -> bool:
        tag = (tag or "").strip()
        files = self._pushable(files)
        if not files:
            print("[git] 无小文件")
            return self._push_git_tag(tag, f"runner[{rid}] {stage or 'sync'}") if tag else True
        msg = f"runner[{rid}] {stage or 'sync'}: small artifacts"
        branch = self._git_branch() or "main"
        with self._git_push_lock():
            try:
                self.ensure_git_identity()
                self.ensure_git_remote()
                self.git("add", "-f", "--", *files)
                if not self._has_staged_or_target_changes(files):
                    print("[git] 无变化，跳过提交")
                    return self._push_git_tag(tag, msg) if tag else True
                if len(files) > 200:
                    self.git("commit", "-m", msg)
                else:
                    self.git("commit", "-m", msg, "--", *files)
                for attempt in range(1, 6):
                    self.git("rebase", "--abort", check=False)
                    self._reattach(branch)
                    r = self.git("push", "origin", f"HEAD:refs/heads/{branch}", check=False, timeout=600)
                    if r.returncode == 0:
                        print(f"[git] 已推送 {len(files)} 个小文件")
                        return self._push_git_tag(tag, msg) if tag else True
                    time.sleep(0.8 * attempt)
                    if self.git("fetch", "origin", branch, check=False, timeout=600).returncode != 0:
                        continue
                    self.git("reset", "-q", f"origin/{branch}", check=False)
                    self.git("add", "-f", "--", *files, check=False)
                    if len(files) > 200:
                        self.git("commit", "-m", msg, check=False)
                    else:
                        self.git("commit", "-m", msg, "--", *files, check=False)
                # Last-resort salvage branch push from main worktree
                salvage_ref = f"refs/heads/salvage/{re.sub(r'[^A-Za-z0-9._-]+', '-', rid or 'run')}"
                sr = self.git("push", "origin", f"HEAD:{salvage_ref}", check=False, timeout=300)
                if sr.returncode == 0:
                    self._write_salvage_stamp(salvage_ref)
                    print(f"[git] {branch} 推送失败，已抢救推送至 {salvage_ref}", flush=True)
                    return False
            except Exception as exc:
                print(f"[git] 主仓库推送异常: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            emerg_ref = self._emergency_git_push(files, rid, branch, msg)
            if emerg_ref:
                print(f"[git] /tmp 隔离紧急推送成功 -> {emerg_ref}", flush=True)
                if emerg_ref == branch:
                    return True
                self._write_salvage_stamp(emerg_ref)
                return False
            self.git_fallback(files, rid)
            return False

    def _push_git_tag(self, tag: str, msg: str) -> bool:
        tag = (tag or "").strip()
        if not tag:
            return True
        head = self.git("rev-parse", "HEAD", check=False).stdout.strip()
        actual = tag
        lsr = self.git("ls-remote", "--tags", "origin", f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}", check=False, timeout=120)
        if lsr.returncode == 0 and lsr.stdout.strip():
            shas = {ln.split()[0] for ln in lsr.stdout.splitlines() if ln.strip()}
            if head and head in shas:
                return True
            actual = f"{tag}-{self.run_id()}"
        if self.git("rev-parse", "-q", "--verify", f"refs/tags/{actual}", check=False).returncode != 0:
            if self.git("tag", "-a", actual, "-m", msg, check=False).returncode != 0:
                return False
        return self.git("push", "origin", f"refs/tags/{actual}", check=False, timeout=180).returncode == 0

    # -------------------------------------------------------------- Manifest & Upload
    def _read_manifest_raw(self, client, bucket: str) -> dict | None:
        try:
            body = client.get_object(Bucket=bucket, Key=self.manifest_key())["Body"].read()
            files = json.loads(body).get("files") or {}
            return {k: v for k, v in files.items() if isinstance(v, dict)}
        except Exception:
            return None

    def read_manifest(self, client, bucket: str) -> dict | None:
        if hasattr(client, "read_merged_manifest"):
            return client.read_merged_manifest(bucket, self.manifest_key())
        return self._read_manifest_raw(client, bucket)

    def _write_manifest(self, client, bucket: str, files: dict) -> None:
        wclient = getattr(client, "write_target", client)
        payload = json.dumps(
            {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": files},
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
        with _manifest_lock(wclient):
            wclient.put_object(
                Bucket=bucket, Key=self.manifest_key(), Body=payload, ContentType="application/json"
            )

    def _merge_manifest(self, client, bucket: str, entries: dict) -> None:
        if not entries:
            return
        wclient = getattr(client, "write_target", client)
        with _manifest_lock(wclient):
            cur = self._read_manifest_raw(wclient, bucket) or {}
            changed = False
            for k, v in entries.items():
                if cur.get(k) != v:
                    cur[k] = v
                    changed = True
            if changed:
                self._write_manifest(wclient, bucket, cur)

    @staticmethod
    def _sha256_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _remote_file_matches(
        self,
        wclient,
        bucket: str,
        rel: str,
        size: int,
        sha256: str,
        prev_entry: dict | None,
    ) -> dict | None:
        """If `prev_entry` from a prior run matches both size and sha256 (and exists on remote), reuse it."""
        if not self.cfg.cross_run_dedup or not isinstance(prev_entry, dict):
            return None
        if prev_entry.get("size") != size or not prev_entry.get("run"):
            return None
        prev_sha = prev_entry.get("sha256")
        if prev_sha and prev_sha != sha256:
            return None
        prev_key = self.b2_key(rel, prev_entry.get("run"))
        if prev_sha == sha256:
            try:
                head = wclient.head_object(Bucket=bucket, Key=prev_key)
                if int(head.get("ContentLength") or -1) == size:
                    return dict(prev_entry)
            except Exception:
                return None
        # Local DirStoreClient can hash directly when older manifest entry lacked sha256
        if hasattr(wclient, "_path"):
            try:
                rp = wclient._path(prev_key)
                if os.path.isfile(rp) and os.path.getsize(rp) == size and self._sha256_file(rp) == sha256:
                    return {"run": prev_entry["run"], "size": size, "sha256": sha256}
            except OSError:
                return None
        return None

    @staticmethod
    def _list_sizes(client, bucket: str, base: str) -> dict[str, int]:
        sizes, token = {}, None
        while True:
            kw: dict = {"Bucket": bucket, "Prefix": base}
            if token:
                kw["ContinuationToken"] = token
            page = client.list_objects_v2(**kw)
            for obj in page.get("Contents", []):
                sizes[obj["Key"][len(base):]] = obj["Size"]
            if not page.get("IsTruncated"):
                return sizes
            token = page.get("NextContinuationToken")

    def upload_files(
        self,
        client,
        bucket: str,
        files: list[str],
        rid: str,
        *,
        latest: bool = True,
        force: bool = False,
        jobs: int | None = None,
    ) -> int:
        wclient = getattr(client, "write_target", client)
        jobs = jobs or self.sync_jobs()
        run_base = f"{self.cfg.b2_prefix}/runs/{rid}/"
        manifest = self._read_manifest_raw(wclient, bucket) if latest else None
        remote = None
        if not force:
            if manifest is not None:
                remote = {rel: e.get("size") for rel, e in manifest.items() if e.get("run") == rid}
            else:
                try:
                    remote = self._list_sizes(wclient, bucket, run_base)
                except Exception:
                    remote = None
        lock = threading.Lock()
        stat = {"up": 0, "skip": 0, "fail": 0}
        entries = {}

        def one(rel: str) -> None:
            path = os.path.join(self.root, rel)
            key = run_base + rel
            try:
                size = os.path.getsize(path)
                sha = ""
                prev_entry = manifest.get(rel) if manifest is not None else None
                # Skip expensive full-file SHA-256 on force=True or when prev_entry size mismatches!
                if (
                    not force
                    and self.cfg.cross_run_dedup
                    and isinstance(prev_entry, dict)
                    and prev_entry.get("size") == size
                ):
                    sha = self._sha256_file(path)
                    reused = self._remote_file_matches(wclient, bucket, rel, size, sha, prev_entry)
                    if reused is not None:
                        with lock:
                            stat["skip"] += 1
                            entries[rel] = reused
                        return
                remote_size = remote.get(rel) if remote is not None else None
                if remote is None and not force:
                    try:
                        remote_size = wclient.head_object(Bucket=bucket, Key=key)["ContentLength"]
                    except Exception:
                        remote_size = None
                if not force and remote_size == size:
                    entry: dict = {"run": rid, "size": size}
                    existing_sha = sha or (
                        str(prev_entry.get("sha256") or "")
                        if isinstance(prev_entry, dict) and prev_entry.get("size") == size
                        else ""
                    )
                    if existing_sha:
                        entry["sha256"] = existing_sha
                    with lock:
                        stat["skip"] += 1
                        entries[rel] = entry
                    return
                if (not force) and latest and self.cfg.cross_run_dedup and not sha and hasattr(wclient, "upload_file_and_sha256"):
                    sha = str(wclient.upload_file_and_sha256(path, bucket, key) or "")
                else:
                    wclient.upload_file(path, bucket, key)
                    if (not force) and latest and self.cfg.cross_run_dedup and not sha:
                        sha = self._sha256_file(path)
                entry = {"run": rid, "size": size}
                if sha:
                    entry["sha256"] = sha
                with lock:
                    stat["up"] += 1
                    entries[rel] = entry
            except Exception as exc:
                with lock:
                    stat["fail"] += 1
                    print(f"[store] FAIL {rel}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(one, files))
        if latest and entries:
            self._merge_manifest(wclient, bucket, dict(entries))
        return stat["fail"]

    # -------------------------------------------------------------- Commands
    @staticmethod
    def _write_marker(path: str, payload: dict) -> None:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, path)

    def _clean_parts(self, base: str | None = None) -> int:
        n = 0
        roots = [base] if base else [os.path.join(self.root, sub) for sub in ("adapters", "artifacts")]
        for r in roots:
            if not os.path.isdir(r):
                continue
            for dirpath, _dirnames, filenames in os.walk(r):
                for name in filenames:
                    head, _, tail = name.rpartition(".part")
                    if not head or not tail.isdigit():
                        continue
                    try:
                        os.remove(os.path.join(dirpath, name))
                        n += 1
                    except OSError:
                        pass
        return n

    def _git_tracked_set(self, prefix: str = "results") -> set[str]:
        if not os.path.isdir(os.path.join(self.root, ".git")):
            return set()
        r = self.git("ls-files", "--", prefix, check=False)
        if r.returncode != 0:
            return set()
        return {ln.strip().replace("\\", "/") for ln in (r.stdout or "").splitlines() if ln.strip()}

    def _git_tracked_result_dirs(self) -> set[str]:
        """Return set of `results/<run_id>` directories that already have git-tracked files."""
        tracked = self._git_tracked_set("results")
        dirs: set[str] = set()
        for rel in tracked:
            parts = rel.split("/")
            if len(parts) >= 3 and parts[0] == "results":
                dirs.add(f"results/{parts[1]}")
        return dirs

    def _backfill_drive_results(
        self,
        client,
        entries: dict[str, tuple[str | None, int | None]],
        *,
        current_run_id: str | None = None,
    ) -> int:
        pri = getattr(client, "primary", client)
        root = getattr(pri, "root", None)
        if not root:
            return 0
        runs_dir = os.path.join(root, *self.cfg.b2_prefix.split("/"), "runs")
        if not os.path.isdir(runs_dir):
            return 0
        tracked = self._git_tracked_set("results")
        tracked_dirs = self._git_tracked_result_dirs() if self.cfg.anti_resurrection else set()
        cur_rid = str(current_run_id).strip() if current_run_id is not None else self.run_id()
        found: dict[str, tuple[str, int]] = {}
        try:
            rids = sorted(d for d in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, d)))
        except OSError:
            return 0
        for rid in rids:
            if self._is_excluded(f"results/{rid}"):
                continue
            res_root = os.path.join(runs_dir, rid, "results")
            if not os.path.isdir(res_root):
                continue
            for dirpath, _, filenames in os.walk(res_root):
                for fn in filenames:
                    if fn.startswith(".") or fn.endswith(".part"):
                        continue
                    full = os.path.join(dirpath, fn)
                    sub = os.path.relpath(full, res_root).replace("\\", "/")
                    if "/" not in sub:
                        continue
                    target_rid = sub.split("/", 1)[0]
                    rel = f"results/{sub}"
                    if self._is_excluded(f"results/{target_rid}") or self._is_excluded(rel) or rel in tracked:
                        continue
                    is_partial = fn.endswith(".partial.jsonl") or fn.endswith(".partial.json")
                    if (
                        self.cfg.anti_resurrection
                        and (not is_partial)
                        and target_rid != cur_rid
                        and (
                            f"results/{target_rid}" in tracked_dirs
                            or os.path.isdir(os.path.join(self.root, "results", target_rid))
                        )
                    ):
                        continue
                    try:
                        sz = os.path.getsize(full)
                    except OSError:
                        continue
                    found[rel] = (rid, sz)
        added = 0
        for rel, pair in found.items():
            if rel not in entries:
                entries[rel] = pair
                added += 1
        return added

    def collect_handoff_partials(
        self,
        *,
        dirs: list[str] | None = None,
        run_dir: str | None = None,
        partial_run_prefix: str | None = None,
        include_completed: bool = False,
    ) -> list[str]:
        """Collect unfinished `*.partial.jsonl` checkpoints safe to push to git (skipping invalidated & completed)."""
        max_bytes = int(float(os.environ.get("SYNC_GITHUB_MAX_MB", str(self.cfg.github_max_mb))) * 1024 * 1024)
        roots: list[str] = []
        if run_dir:
            roots.append(run_dir)
        elif dirs:
            roots.extend(dirs)
        else:
            for cand in ("partial", "results"):
                if os.path.isdir(os.path.join(self.root, cand)):
                    roots.append(cand)
        prefix = str(partial_run_prefix or "").strip()
        out: list[str] = []
        seen: set[str] = set()
        for sub in roots:
            base = sub if os.path.isabs(sub) else os.path.join(self.root, sub)
            if not os.path.isdir(base):
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(
                    d for d in dirnames if not os.path.isfile(os.path.join(dirpath, d, "INVALIDATED.json"))
                )
                if os.path.isfile(os.path.join(dirpath, "INVALIDATED.json")):
                    continue
                for fn in sorted(filenames):
                    if not (fn.endswith(".partial.jsonl") or fn.endswith(".partial.json")):
                        continue
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, self.root).replace("\\", "/")
                    if rel in seen or self._is_excluded(rel):
                        continue
                    if prefix:
                        parts = rel.split("/")
                        if not (len(parts) >= 3 and parts[0] == "results" and parts[1].startswith(prefix)):
                            continue
                    if not include_completed:
                        stem = fn[:-len(".partial.jsonl")] if fn.endswith(".partial.jsonl") else fn[:-len(".partial.json")]
                        if os.path.isfile(os.path.join(dirpath, f"{stem}.json")):
                            continue
                    try:
                        sz = os.path.getsize(full)
                    except OSError:
                        continue
                    if sz <= 0 or sz > max_bytes:
                        continue
                    seen.add(rel)
                    out.append(rel)
        return sorted(out)

    def cmd_classify(self) -> int:
        rid = self.run_id()
        sdir = self.store_dir()
        dest_desc = (
            f"Drive:{sdir}/{self.cfg.b2_prefix}/runs/{rid}/"
            if sdir
            else "(no store configured)"
        )
        print(f"run_id = {rid}   store = {dest_desc}")
        n_git = n_b2 = 0
        for rel in self.walk_artifacts():
            dest, why = self.classify(rel)
            n_git += dest == "git"
            n_b2 += dest == "b2"
            print(f"  [{dest:>3}] {rel}  ({why})")
        print(f"共 {n_git + n_b2} 个文件: git {n_git} / store {n_b2}")
        return 0

    def cmd_push(
        self,
        *,
        run_id: str | None = None,
        stage: str | None = None,
        tag: str | None = None,
        git_only: bool = False,
        b2_only: bool = False,
        force: bool = False,
        jobs: int | None = None,
        only_run_id: str | None = None,
        include_partial: bool = False,
        partial_run_prefix: str | None = None,
    ) -> int:
        rid = run_id or self.run_id()
        arts = self.walk_artifacts(only_run_id=only_run_id)
        small = [p for p in arts if self.classify(p)[0] == "git"]
        big = [p for p in arts if self.classify(p)[0] == "b2"]
        if include_partial:
            for pf in self.collect_handoff_partials(partial_run_prefix=partial_run_prefix):
                if pf not in small:
                    small.append(pf)
        ok = True
        if not git_only and big:
            if not self.store_configured(write=True):
                print(f"[store] 未配置可写主存储，跳过 {len(big)} 个大文件上传", flush=True)
            else:
                failed = self.upload_files(
                    self.client(), self.store_bucket(), big, rid, force=force, jobs=jobs
                )
                ok = ok and failed == 0
        if not b2_only:
            t = (tag or os.environ.get("VR_PATCH_TAG") or "").strip()
            ok = self.git_push(small, rid, stage, tag=t) and ok
        return 0 if ok else 1

    def cmd_push_file(
        self,
        rels: list[str],
        *,
        run_id: str | None = None,
        force: bool = False,
        jobs: int | None = None,
    ) -> int:
        if not self.store_configured(write=True):
            return 0
        clean = [r.strip().replace("\\", "/").lstrip("./") for r in rels if r.strip()]
        clean = [r for r in clean if os.path.exists(os.path.join(self.root, r))]
        if not clean:
            return 1
        failed = self.upload_files(
            self.client(), self.store_bucket(), clean, run_id or self.run_id(), force=force, jobs=jobs
        )
        return 0 if failed == 0 else 1

    def cmd_push_shared(self, rels: list[str] | None = None, *, force: bool = False) -> int:
        if not self.store_configured(write=True):
            return 0
        bucket = self.store_bucket()
        targets = [
            r.strip().replace("\\", "/").lstrip("./")
            for r in (rels or list(self.cfg.whitelist_files))
            if r.strip()
        ]
        targets = [r for r in targets if os.path.exists(os.path.join(self.root, r))]
        if not targets:
            return 1
        cli = self.client()
        wcli = getattr(cli, "write_target", cli)
        failed = 0
        for rel in targets:
            path = os.path.join(self.root, rel)
            key = self.b2_key(rel, "shared")
            sz = os.path.getsize(path)
            try:
                if not force:
                    try:
                        if int(wcli.head_object(Bucket=bucket, Key=key).get("ContentLength") or -1) == sz:
                            continue
                    except Exception:
                        pass
                wcli.upload_file(path, bucket, key)
            except Exception:
                failed += 1
        return 0 if failed == 0 else 1

    def cmd_push_partial(
        self,
        *,
        dirs: list[str] | None = None,
        files: list[str] | None = None,
        run_id: str | None = None,
        run_dir: str | None = None,
        partial_run_prefix: str | None = None,
        include_completed: bool = False,
        if_changed_stamp: str | None = None,
        git: bool = True,
        store: bool = True,
        force: bool = False,
        stage: str | None = None,
    ) -> int:
        """Push `*.partial.jsonl` eval checkpoints for seamless cross-machine/deadline handoff."""
        rid = run_id or self.run_id()
        if files is not None:
            found = []
            for fp in files:
                full = fp if os.path.isabs(fp) else os.path.join(self.root, fp)
                if not os.path.isfile(full):
                    continue
                try:
                    rel = os.path.relpath(full, self.root).replace("\\", "/")
                except ValueError:
                    continue
                if not rel.startswith("..") and not self._is_excluded(rel):
                    found.append(rel)
            found = sorted(set(found))
        else:
            found = self.collect_handoff_partials(
                dirs=dirs,
                run_dir=run_dir,
                partial_run_prefix=partial_run_prefix,
                include_completed=include_completed,
            )
        if not found:
            print("[sync] no *.partial.jsonl checkpoints found", flush=True)
            return 0
        sig_str = ""
        if if_changed_stamp:
            parts_sig = []
            for rel in found:
                try:
                    st = os.stat(os.path.join(self.root, rel))
                    parts_sig.append(f"{rel}:{st.st_size}:{st.st_mtime_ns}")
                except OSError:
                    continue
            sig_str = hashlib.sha256("\n".join(parts_sig).encode("utf-8")).hexdigest()
            try:
                if os.path.isfile(if_changed_stamp) and open(if_changed_stamp, encoding="utf-8").read().strip() == sig_str:
                    return 0
            except OSError:
                pass
        ok = True
        if store and self.store_configured(write=True):
            failed = self.upload_files(self.client(), self.store_bucket(), found, rid, latest=True, force=bool(force))
            ok = ok and (failed == 0)
        if git:
            ok = self.git_push(found, rid, stage or "partial-handoff") and ok
        if ok and if_changed_stamp and sig_str:
            try:
                with open(if_changed_stamp, "w", encoding="utf-8") as fh:
                    fh.write(sig_str + "\n")
            except OSError:
                pass
        return 0 if ok else 1

    def cmd_push_fail(
        self,
        log_path: str,
        *,
        run_id: str | None = None,
        log_dir: str | None = None,
        git: bool = False,
        stage: str | None = None,
    ) -> int:
        if (os.environ.get("VR_ARCHIVE_FAIL_LOGS") or "1").lower() in ("0", "false", "no"):
            return 0
        rid = run_id or self.run_id()
        rel = os.path.relpath(log_path, self.root).replace("\\", "/")
        if not os.path.exists(os.path.join(self.root, rel)):
            return 0
        files = [rel]
        if log_dir:
            base = log_dir if os.path.isabs(log_dir) else os.path.join(self.root, log_dir)
            for fn in sorted(glob.glob(os.path.join(base, "**", "*.log"), recursive=True)):
                files.append(os.path.relpath(fn, self.root).replace("\\", "/"))
        ok = True
        if self.store_configured(write=True):
            failed = self.upload_files(self.client(), self.store_bucket(), files, rid, latest=False)
            ok = failed == 0
        if git:
            ok = self.git_push(files, rid, stage or "fail") and ok
        return 0 if ok else 1

    def cmd_restore(
        self,
        *,
        force: bool = False,
        jobs: int | None = None,
        max_size_kb: float | None = None,
        marker: str | None = None,
        prefixes: list[str] | None = None,
    ) -> int:
        if not self.store_configured(write=False):
            print("[store] 未配置持久化存储，跳过 restore", flush=True)
            if marker:
                self._write_marker(
                    marker,
                    {
                        "ok": 0, "fail": 0, "skip": 0, "missing": [],
                        "total": 0, "wanted": 0, "max_size_kb": max_size_kb,
                        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "pid": os.getpid(),
                    },
                )
            return 0
        bucket = self.store_bucket()
        cli = self.client()
        n_jobs = jobs or self.sync_jobs()
        manifest = self.read_manifest(cli, bucket)
        if manifest:
            entries = {rel: (e.get("run"), e.get("size")) for rel, e in manifest.items()}
        else:
            base = f"{self.cfg.b2_prefix}/latest/"
            entries = {rel: (None, size) for rel, size in self._list_sizes(cli, bucket, base).items()}
        self._backfill_drive_results(cli, entries)
        for rel in self.cfg.whitelist_files:
            if rel in entries or not rel:
                continue
            try:
                head = cli.head_object(Bucket=bucket, Key=self.b2_key(rel, "shared"))
                entries[rel] = ("shared", int(head.get("ContentLength") or 0))
            except Exception:
                continue
        self._clean_parts()
        raw_prefs = prefixes
        if not raw_prefs:
            env_p = os.environ.get("VR_RESTORE_PREFIXES", "").strip()
            if env_p:
                raw_prefs = [x.strip() for x in env_p.split(",") if x.strip()]
        tracked_dirs = self._git_tracked_result_dirs() if (self.cfg.anti_resurrection and not force) else set()
        cur_rid = self.run_id()
        max_bytes = None if not max_size_kb else max_size_kb * 1024
        work: list[tuple[str, str, str, int]] = []
        n_skip = 0
        for rel, (rid, size) in entries.items():
            if not rel or rel.endswith("/") or self._is_excluded(rel):
                continue
            if raw_prefs:
                if not any(
                    rel.startswith(pf) or fnmatch.fnmatch(rel, pf) or fnmatch.fnmatch(rel, pf.rstrip("/") + "/*")
                    for pf in raw_prefs
                ):
                    continue
            if tracked_dirs:
                is_partial = rel.endswith(".partial.jsonl") or rel.endswith(".partial.json")
                parts = rel.split("/")
                if (
                    (not is_partial)
                    and len(parts) >= 3
                    and parts[0] == "results"
                    and f"results/{parts[1]}" in tracked_dirs
                    and parts[1] != cur_rid
                ):
                    n_skip += 1
                    continue
            if max_bytes is not None and size is not None and size > max_bytes:
                continue
            target = os.path.join(self.root, rel)
            if not force and os.path.exists(target) and (size is None or os.path.getsize(target) == size):
                n_skip += 1
                continue
            if self.cfg.adopt_rel_fn is not None:
                twin_rel = self.cfg.adopt_rel_fn(rel)
                twin = os.path.join(self.root, *twin_rel.split("/"))
                if not force and twin != target and os.path.exists(twin) and (size is None or os.path.getsize(twin) == size):
                    n_skip += 1
                    continue
            work.append((rel, self.b2_key(rel, rid), target, size or 0))

        if max_bytes is None:
            steps_prefix = f"{self.cfg.b2_prefix}/steps/"
            try:
                for page in cli.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=steps_prefix):
                    for obj in page.get("Contents", []):
                        key = obj["Key"]
                        sub = key[len(steps_prefix):].lstrip("/")
                        parts = sub.split("/")
                        if len(parts) < 3 or not parts[1].startswith("step"):
                            continue
                        tag, step_dir, tail = parts[0], parts[1], "/".join(parts[2:])
                        if not tail or tail.endswith("/"):
                            continue
                        if os.path.exists(os.path.join(self.root, "adapters", tag, ".trained")):
                            continue
                        rel = f"adapters/{tag}/steps/{step_dir}/{tail}"
                        sz = int(obj.get("Size") or 0)
                        target = os.path.join(self.root, *rel.split("/"))
                        if not force and os.path.exists(target) and os.path.getsize(target) == sz:
                            n_skip += 1
                            continue
                        work.append((rel, key, target, sz))
            except Exception:
                pass

        work.sort(
            key=lambda it: (
                2 if ("/steps/" in it[0] and it[0].endswith(("/arch.txt", "/ready.marker"))) else (0 if it[3] < 262144 else 1),
                0 if it[0].endswith(".json") else 1,
                -it[3],
            )
        )
        lock = threading.Lock()
        n_ok = 0
        failed: list[tuple[str, str, str, int]] = []

        def one(item: tuple[str, str, str, int]) -> None:
            nonlocal n_ok
            rel, key, target, _size = item
            tmp = f"{target}.part{os.getpid()}"
            try:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                cli.download_file(bucket, key, tmp)
                os.replace(tmp, target)
                with lock:
                    n_ok += 1
            except Exception as exc:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                with lock:
                    failed.append(item)
                    print(f"[store] restore FAIL {rel}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            list(pool.map(one, work))
        if failed:
            retry, failed[:] = list(failed), []
            with ThreadPoolExecutor(max_workers=min(2, len(retry))) as pool:
                list(pool.map(one, retry))

        hydrated_keys = getattr(cli, "hydrated_keys", None)
        if hydrated_keys and hasattr(cli, "primary"):
            hydrated_entries = {}
            for rel, (rid, size) in entries.items():
                if rid == "shared":
                    continue
                if self.b2_key(rel, rid) in hydrated_keys:
                    sz = size
                    p = os.path.join(self.root, rel)
                    if sz is None and os.path.exists(p):
                        sz = os.path.getsize(p)
                    hydrated_entries[rel] = {"run": rid or "", "size": sz}
            if hydrated_entries:
                self._merge_manifest(cli.primary, bucket, hydrated_entries)

        print(
            f"[restore] dl={n_ok} skip={n_skip}"
            f"{f' fail={len(failed)}' if failed else ''}",
            flush=True,
        )
        if marker:
            self._write_marker(
                marker,
                {
                    "ok": n_ok, "fail": len(failed), "skip": n_skip,
                    "missing": [rel for rel, *_ in failed],
                    "total": len(entries), "wanted": len(work),
                    "max_size_kb": max_size_kb,
                    "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "pid": os.getpid(),
                },
            )
        return 0 if not failed else 1

    def cmd_manifest(self, as_json: bool = False) -> int:
        m = self.read_manifest(self.client(), self.store_bucket()) or {}
        if as_json:
            print(json.dumps(m, ensure_ascii=False, sort_keys=True))
        else:
            for rel, e in sorted(m.items()):
                print(f"{int(e.get('size') or 0):>12} {e.get('run')} {rel}")
        return 0

    def cmd_archive_run(
        self,
        ckpt_dir: str,
        *,
        tag: str | None = None,
        adapter_dir: str | None = None,
        run_id: str | None = None,
        tmp_dir: str | None = None,
        if_missing: bool = False,
        prune: bool = False,
    ) -> int:
        if not self.store_configured(write=True):
            return 0
        bucket = self.store_bucket()
        cli = self.client()
        wcli = getattr(cli, "write_target", cli)
        rid = run_id or self.run_id()
        dirs = [d for d in sorted(glob.glob(f"{ckpt_dir}_ep*")) if os.path.isdir(d)]
        if adapter_dir and os.path.isdir(adapter_dir):
            dirs.append(adapter_dir)
        if not dirs:
            return 0
        t = tag or os.path.basename(ckpt_dir.rstrip("/\\"))
        key = f"{self.cfg.b2_prefix}/runs/{rid}/ckpts/{t}_ckpts.tar.gz"
        if if_missing:
            try:
                wcli.head_object(Bucket=bucket, Key=key)
                if prune:
                    self.prune_ckpt_dirs(ckpt_dir, t, bucket=bucket, rid=rid)
                return 0
            except Exception:
                pass
        td = tempfile.mkdtemp(prefix="vr_allckpt_", dir=tmp_dir)
        out = os.path.join(td, f"{t}_ckpts.tar.gz")
        try:
            with tarfile.open(out, "w:gz", compresslevel=6) as tf:
                for d in dirs:
                    tf.add(d, arcname=os.path.basename(d))
            wcli.upload_file(out, bucket, key)
            if prune:
                self.prune_ckpt_dirs(ckpt_dir, t, bucket=bucket, rid=rid)
            return 0
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def prune_ckpt_dirs(
        self,
        ckpt_dir: str,
        tag: str,
        *,
        bucket: str | None = None,
        rid: str | None = None,
        dry: bool = False,
    ) -> float:
        base = ckpt_dir if os.path.isabs(ckpt_dir) else os.path.join(self.root, ckpt_dir)
        dirs = [d for d in sorted(glob.glob(f"{base}_ep*")) if os.path.isdir(d)]
        if not dirs:
            return 0.0
        if not dry:
            bucket = bucket or self.store_bucket()
            rid = rid or self.run_id()
            key = f"{self.cfg.b2_prefix}/runs/{rid}/ckpts/{tag}_ckpts.tar.gz"
            cli = self.client()
            wcli = getattr(cli, "write_target", cli)
            try:
                wcli.head_object(Bucket=bucket, Key=key)
            except Exception:
                return 0.0
        freed = 0.0
        for d in dirs:
            sz = 0.0
            for dp, _, fns in os.walk(d):
                for fn in fns:
                    try:
                        sz += os.path.getsize(os.path.join(dp, fn))
                    except OSError:
                        pass
            sz /= 1e6
            if dry:
                freed += sz
                continue
            try:
                shutil.rmtree(d)
                freed += sz
            except OSError:
                pass
        return freed

    def push(self, **kwargs) -> int:
        return self.cmd_push(**kwargs)

    def restore(self, **kwargs) -> int:
        return self.cmd_restore(**kwargs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dual-track Git + Persistent Store Sync")
    ap.add_argument("--workdir", default=os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
    ap.add_argument("--namespace", default=None, help="Object store namespace (e.g. project/v1)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("classify", help="Dry-run: show file classification")

    p = sub.add_parser("push", help="Push small files to git + large files to store")
    p.add_argument("--run-id", default=None)
    p.add_argument("--stage", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--git-only", action="store_true")
    p.add_argument("--b2-only", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--only-run", dest="only_run", default=None)
    p.add_argument("--include-partial", action="store_true")
    p.add_argument("--partial-run-prefix", default=None)

    p = sub.add_parser("push-file", help="Upload specific relative files to store")
    p.add_argument("--rel", action="append", required=True)
    p.add_argument("--run-id", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--jobs", type=int, default=None)

    p = sub.add_parser("push-shared", help="Upload shared cross-arch files")
    p.add_argument("--rel", action="append", default=None)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("push-partial", help="Push *.partial.jsonl checkpoints for cross-pod resume")
    p.add_argument("--dir", action="append", default=None, help="Directory to scan (default: partial + results)")
    p.add_argument("--run-id", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--partial-run-prefix", default=None)
    p.add_argument("--include-completed", action="store_true")
    p.add_argument("--if-changed-stamp", default=None)
    p.add_argument("--no-git", action="store_true")
    p.add_argument("--no-store", action="store_true")
    p.add_argument("--stage", default=None)

    p = sub.add_parser("push-fail", help="Upload failure logs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--log", required=True)
    p.add_argument("--log-dir", default=None)
    p.add_argument("--git", action="store_true")
    p.add_argument("--stage", default=None)

    p = sub.add_parser("restore", help="Restore artifacts from persistent store")
    p.add_argument("--force", action="store_true")
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--max-size-kb", type=float, default=None)
    p.add_argument("--marker", default=None)
    p.add_argument("--prefix", action="append", default=None)

    p = sub.add_parser("manifest", help="Print persisted latest manifest")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("archive-run", help="Archive epoch ckpts into tar.gz")
    p.add_argument("--tag", default=None)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--adapter-dir", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--tmp-dir", default=None)
    p.add_argument("--if-missing", action="store_true")
    p.add_argument("--prune", action="store_true")

    p = sub.add_parser("prune-ckpts", help="Prune local epoch ckpts after archive verified")
    p.add_argument("--tag", default=None)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--run-id", default=None)
    p.add_argument("--dry-run", action="store_true")

    sub.add_parser("git-preflight", help="Align local git branch with origin safely")

    args = ap.parse_args(argv)
    cfg = SyncConfig(workdir=args.workdir, namespace=args.namespace or "")
    sync = DualTrackSync(cfg)

    if args.cmd == "classify":
        return sync.cmd_classify()
    if args.cmd == "push":
        return sync.cmd_push(
            run_id=args.run_id,
            stage=args.stage,
            tag=args.tag,
            git_only=args.git_only,
            b2_only=args.b2_only,
            force=args.force,
            jobs=args.jobs,
            only_run_id=args.only_run,
            include_partial=args.include_partial,
            partial_run_prefix=args.partial_run_prefix,
        )
    if args.cmd == "push-file":
        return sync.cmd_push_file(args.rel, run_id=args.run_id, force=args.force, jobs=args.jobs)
    if args.cmd == "push-shared":
        return sync.cmd_push_shared(args.rel, force=args.force)
    if args.cmd == "push-partial":
        return sync.cmd_push_partial(
            dirs=args.dir,
            run_id=args.run_id,
            run_dir=args.run_dir,
            partial_run_prefix=args.partial_run_prefix,
            include_completed=args.include_completed,
            if_changed_stamp=args.if_changed_stamp,
            git=not args.no_git,
            store=not args.no_store,
            stage=args.stage,
        )
    if args.cmd == "push-fail":
        return sync.cmd_push_fail(
            args.log, run_id=args.run_id, log_dir=args.log_dir, git=args.git, stage=args.stage
        )
    if args.cmd == "restore":
        return sync.cmd_restore(
            force=args.force,
            jobs=args.jobs,
            max_size_kb=args.max_size_kb,
            marker=args.marker,
            prefixes=args.prefix,
        )
    if args.cmd == "manifest":
        return sync.cmd_manifest(as_json=args.json)
    if args.cmd == "archive-run":
        return sync.cmd_archive_run(
            args.ckpt_dir,
            tag=args.tag,
            adapter_dir=args.adapter_dir,
            run_id=args.run_id,
            tmp_dir=args.tmp_dir,
            if_missing=args.if_missing,
            prune=args.prune,
        )
    if args.cmd == "prune-ckpts":
        freed = sync.prune_ckpt_dirs(
            args.ckpt_dir,
            args.tag or os.path.basename(args.ckpt_dir.rstrip("/\\")),
            rid=args.run_id,
            dry=args.dry_run,
        )
        print(f"[prune] 腾出 {freed:.0f}MB")
        return 0
    if args.cmd == "git-preflight":
        return sync.git_preflight()
    return 2


if __name__ == "__main__":
    sys.exit(main())
