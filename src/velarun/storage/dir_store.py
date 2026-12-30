"""Directory-backed S3-compatible object store (`DirStoreClient`), manifest locking, and purge planner."""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import posixpath
import shutil
import tempfile
import threading

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]


DEFAULT_LARGE_EXTS: tuple[str, ...] = (".safetensors", ".pt", ".bin", ".pth", ".ckpt")


class _BodyStream:
    """Minimal readable stream matching S3 StreamingBody."""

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
    """S3-compatible `list_objects_v2` paginator."""

    def __init__(self, client: "DirStoreClient") -> None:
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
    """S3-compatible object store backed by a mounted directory (e.g. Google Drive or persistent volume)."""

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


__all__ = [
    "DEFAULT_LARGE_EXTS",
    "DirStoreClient",
    "_BodyStream",
    "_DirPaginator",
    "_manifest_lock",
    "plan_purge",
]
