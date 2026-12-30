"""Pure-Python Google Drive REST API v3 client, parallel resume, and incremental background sync."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Sequence

from velarun.host.colab_env import _StartupTimer, _cprint

_RETRY_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


class PureDriveV3:
    """Thread-safe pure-Python Google Drive REST API v3 client (zero `drive.mount`, zero `rclone`)."""

    def __init__(self, client_id: str, client_secret: str, refresh_token: str) -> None:
        self._client_id = str(client_id).strip()
        self._client_secret = str(client_secret).strip()
        self._refresh_token = str(refresh_token).strip()
        self._lock = threading.Lock()
        self._key_locks_guard = threading.Lock()
        self._key_locks: dict[tuple[str, str], threading.Lock] = {}
        self._token: str | None = None
        self._exp: float = 0.0
        self._folder_cache: dict[tuple[str, ...], str] = {}
        self._file_id_cache: dict[tuple[str, str], str] = {}
        self._tls = threading.local()

    def _session(self) -> Any:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            import requests

            sess = requests.Session()
            self._tls.session = sess
        return sess

    def _key_lock(self, key: tuple[str, str]) -> threading.Lock:
        with self._key_locks_guard:
            lk = self._key_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._key_locks[key] = lk
            return lk

    def _invalidate_token(self) -> None:
        with self._lock:
            self._token = None
            self._exp = 0.0

    def _headers(self, *, force_refresh: bool = False) -> dict[str, str]:
        with self._lock:
            now = time.time()
            if force_refresh or (not self._token) or now > self._exp - 120.0:
                import requests

                last_exc: Exception | None = None
                for attempt in range(5):
                    try:
                        r = requests.post(
                            "https://oauth2.googleapis.com/token",
                            data={
                                "client_id": self._client_id,
                                "client_secret": self._client_secret,
                                "refresh_token": self._refresh_token,
                                "grant_type": "refresh_token",
                            },
                            timeout=30,
                        )
                        if r.status_code in _RETRY_HTTP_CODES and attempt < 4:
                            time.sleep(min(15.0, 0.5 * (2**attempt) + random.uniform(0.0, 0.25)))
                            continue
                        r.raise_for_status()
                        d = r.json()
                        self._token = str(d["access_token"])
                        self._exp = time.time() + float(d.get("expires_in", 3600))
                        last_exc = None
                        break
                    except requests.RequestException as exc:
                        last_exc = exc
                        if attempt < 4:
                            time.sleep(min(15.0, 0.5 * (2**attempt) + random.uniform(0.0, 0.25)))
                if last_exc is not None:
                    raise last_exc
            return {"Authorization": f"Bearer {self._token}"}

    def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        max_attempts: int = 5,
        allow_404: bool = False,
        **kwargs: Any,
    ) -> Any:
        import requests

        sess = self._session()
        extra_hdrs = dict(headers) if headers else {}
        data_obj = kwargs.get("data")
        last_exc: Exception | None = None
        need_refresh = False
        for attempt in range(max(1, int(max_attempts))):
            if attempt > 0 and data_obj is not None and hasattr(data_obj, "seek"):
                try:
                    data_obj.seek(0)
                except OSError:
                    pass
            req_hdrs = {**self._headers(force_refresh=need_refresh), **extra_hdrs}
            need_refresh = False
            try:
                r = sess.request(method, url, headers=req_hdrs, **kwargs)
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 < max_attempts:
                    time.sleep(min(15.0, 0.5 * (2**attempt) + random.uniform(0.0, 0.25)))
                    continue
                raise
            if r.status_code == 401 and attempt + 1 < max_attempts:
                self._invalidate_token()
                need_refresh = True
                continue
            if r.status_code in _RETRY_HTTP_CODES and attempt + 1 < max_attempts:
                retry_after = r.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else (0.5 * (2**attempt) + random.uniform(0.0, 0.25))
                except ValueError:
                    delay = 0.5 * (2**attempt) + random.uniform(0.0, 0.25)
                time.sleep(min(15.0, max(0.1, delay)))
                continue
            if allow_404 and r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Drive request exhausted retries: {method} {url}")

    def list_children(
        self,
        parent_id: str,
        *,
        name: str | None = None,
        mime: str | None = None,
        order_by: str | None = "modifiedTime desc",
    ) -> list[dict[str, Any]]:
        q = [f"'{parent_id}' in parents", "trashed = false"]
        if name is not None:
            esc = name.replace("'", "\\'")
            q.append(f"name = '{esc}'")
        if mime is not None:
            q.append(f"mimeType = '{mime}'")
        out: list[dict[str, Any]] = []
        tok: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": " and ".join(q),
                "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,size)",
                "pageSize": 1000,
            }
            if order_by:
                params["orderBy"] = order_by
            if tok:
                params["pageToken"] = tok
            r = self._request_with_retry(
                "GET",
                "https://www.googleapis.com/drive/v3/files",
                params=params,
                timeout=30,
            )
            body = r.json()
            out.extend(body.get("files", []))
            tok = body.get("nextPageToken")
            if not tok:
                break
        return out

    def ensure_subpath(self, root_id: str, path_parts: Sequence[str]) -> str:
        """Ensure nested folder path under `root_id`, guarded by per-(parent_id, name) lock."""
        cur = str(root_id)
        acc: tuple[str, ...] = (cur,)
        for part_raw in path_parts:
            part = str(part_raw)
            if not part or part == ".":
                continue
            acc = acc + (part,)
            with self._lock:
                cached = self._folder_cache.get(acc)
            if cached is not None:
                cur = cached
                continue
            with self._key_lock((cur, f"dir:{part}")):
                with self._lock:
                    cached = self._folder_cache.get(acc)
                if cached is not None:
                    cur = cached
                    continue
                hits = self.list_children(cur, name=part, mime="application/vnd.google-apps.folder")
                if hits:
                    cur = str(hits[0]["id"])
                else:
                    r = self._request_with_retry(
                        "POST",
                        "https://www.googleapis.com/drive/v3/files",
                        headers={"Content-Type": "application/json"},
                        json={
                            "name": part,
                            "mimeType": "application/vnd.google-apps.folder",
                            "parents": [cur],
                        },
                        timeout=30,
                    )
                    cur = str(r.json()["id"])
                with self._lock:
                    self._folder_cache[acc] = cur
        return cur

    def ensure_folder(self, path_parts: Sequence[str]) -> str:
        return self.ensure_subpath("root", path_parts)

    def download_file(self, file_id: str, dst_path: Path) -> None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        r = self._request_with_retry(
            "GET",
            f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media",
            stream=True,
            timeout=120,
        )
        tmp = dst_path.with_name(f"{dst_path.name}.{threading.get_ident()}.tmp")
        try:
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp, dst_path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def upload_or_update(self, parent_id: str, local_path: Path, remote_name: str | None = None) -> str:
        name = remote_name or local_path.name
        cache_key = (parent_id, name)

        def _patch_stream(file_id: str) -> Any:
            with open(local_path, "rb") as fh:
                return self._request_with_retry(
                    "PATCH",
                    f"https://www.googleapis.com/upload/drive/v3/files/{file_id}?uploadType=media",
                    headers={"Content-Type": "application/octet-stream"},
                    data=fh,
                    timeout=120,
                    allow_404=True,
                )

        with self._lock:
            fid = self._file_id_cache.get(cache_key)
        if fid is not None:
            r = _patch_stream(fid)
            if r.status_code != 404:
                return fid
            with self._lock:
                self._file_id_cache.pop(cache_key, None)
            fid = None

        with self._key_lock(cache_key):
            with self._lock:
                fid = self._file_id_cache.get(cache_key)
            if fid is None:
                hits = self.list_children(parent_id, name=name)
                if hits:
                    fid = str(hits[0]["id"])
                    with self._lock:
                        self._file_id_cache[cache_key] = fid
            if fid is not None:
                r = _patch_stream(fid)
                if r.status_code != 404:
                    return fid
                with self._lock:
                    self._file_id_cache.pop(cache_key, None)

            r_meta = self._request_with_retry(
                "POST",
                "https://www.googleapis.com/drive/v3/files",
                headers={"Content-Type": "application/json"},
                json={"name": name, "parents": [parent_id]},
                timeout=30,
            )
            new_fid = str(r_meta.json()["id"])
            try:
                r_up = _patch_stream(new_fid)
                if r_up.status_code == 404:
                    raise RuntimeError(f"Drive file {new_fid} disappeared during media upload")
            except BaseException:
                with self._lock:
                    self._file_id_cache.pop(cache_key, None)
                try:
                    self._request_with_retry(
                        "DELETE",
                        f"https://www.googleapis.com/drive/v3/files/{new_fid}",
                        max_attempts=2,
                        allow_404=True,
                        timeout=15,
                    )
                except Exception:
                    pass
                raise
            with self._lock:
                self._file_id_cache[cache_key] = new_fid
            return new_fid


def resume_from_drive(
    drive: PureDriveV3,
    *,
    project: str,
    run_prefix: str,
    force_new_run: bool,
    work_root: Path,
    skip_resume_exts: Sequence[str] = (".log", ".md", ".pt"),
    skip_resume_names: Sequence[str] = (),
    timer: _StartupTimer | None = None,
    quiet: bool = False,
    stats_out: dict[str, Any] | None = None,
) -> tuple[str, str, Path, dict[str, tuple[int, int]]]:
    """Match or create `RUN_ID` on Drive and recursively restore checkpoints in parallel (up to 8 workers)."""
    t_list = time.perf_counter()
    runs_fid = drive.ensure_folder([project, "runs"])
    existing_runs = [
        f
        for f in drive.list_children(runs_fid, mime="application/vnd.google-apps.folder")
        if str(f["name"]).startswith(run_prefix)
    ]
    reused_run = bool(existing_runs and not force_new_run)
    if reused_run:
        run_id = str(existing_runs[0]["name"])
        run_remote_fid = str(existing_runs[0]["id"])
        if not quiet:
            _cprint(f"[Resume] Reusing latest Drive RUN_ID={run_id}")
    else:
        run_id = run_prefix + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_remote_fid = drive.ensure_folder([project, "runs", run_id])
        if not quiet:
            _cprint(f"[Resume] Created fresh RUN_ID={run_id}")

    out_dir = work_root / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    uploaded_sig: dict[str, tuple[int, int]] = {}
    remote_entries: list[tuple[str, dict[str, Any]]] = []
    seen_rels: set[str] = set()
    walk_lock = threading.Lock()

    prune_resume_dirs = {"_vr_state", "__pycache__", ".git", ".tmp"}

    def _walk_remote(folder_id: str, rel_parts: tuple[str, ...]) -> None:
        children = drive.list_children(folder_id, order_by=None)
        seen_sub: set[str] = set()
        subdirs: list[tuple[str, tuple[str, ...]]] = []
        for rf in children:
            rname = str(rf.get("name") or "")
            if not rname or rname in seen_sub:
                continue
            seen_sub.add(rname)
            if rf.get("mimeType") == "application/vnd.google-apps.folder":
                sub_parts = rel_parts + (rname,)
                sub_fid = str(rf["id"])
                with drive._lock:
                    drive._folder_cache.setdefault((run_remote_fid, *sub_parts), sub_fid)
                if rname in prune_resume_dirs:
                    continue
                subdirs.append((sub_fid, sub_parts))
                continue
            rel_posix = "/".join((*rel_parts, rname)) if rel_parts else rname
            with walk_lock:
                if rel_posix in seen_rels:
                    continue
                seen_rels.add(rel_posix)
                remote_entries.append((rel_posix, rf))
            with drive._lock:
                drive._file_id_cache.setdefault((folder_id, rname), str(rf["id"]))
        if len(subdirs) > 1:
            with ThreadPoolExecutor(max_workers=min(6, len(subdirs))) as ex_w:
                futs_w = [ex_w.submit(_walk_remote, sfid, sp) for sfid, sp in subdirs]
                for fw in as_completed(futs_w):
                    fw.result()
        elif len(subdirs) == 1:
            _walk_remote(subdirs[0][0], subdirs[0][1])

    _walk_remote(run_remote_fid, ())
    if timer is not None:
        timer.record("resume_list_remote", time.perf_counter() - t_list)

    skip_exts = tuple(str(x).lower() for x in skip_resume_exts)
    skip_names = set(str(x) for x in skip_resume_names)

    def _parse_drive_mtime(raw_ts: Any) -> float | None:
        if not raw_ts:
            return None
        try:
            s = str(raw_ts).strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except Exception:
            return None

    def _should_skip(rel_posix: str, rf: dict[str, Any]) -> bool:
        name = str(rf["name"])
        low = name.lower()
        if name == "run.log" or (name.startswith("vr_") and name.endswith(".log")):
            return True
        if name in skip_names or rel_posix in skip_names or any(low.endswith(ext) for ext in skip_exts):
            return True
        dst = out_dir / rel_posix
        rsize = int(rf["size"]) if rf.get("size") is not None else None
        if dst.is_file() and rsize is not None:
            st = dst.stat()
            lsize = st.st_size
            if lsize == rsize:
                uploaded_sig[rel_posix] = (st.st_mtime_ns, st.st_size)
                return True
            if name.endswith(".partial.jsonl") and lsize > rsize:
                return True
            if name.endswith((".json", ".jsonl")):
                rmtime = _parse_drive_mtime(rf.get("modifiedTime"))
                if lsize > rsize or (rmtime is not None and st.st_mtime > rmtime + 1.0):
                    return True
        return False

    to_download = [(rel, rf) for rel, rf in remote_entries if not _should_skip(rel, rf)]
    res_n, res_bytes, dt_dl = 0, 0, 0.0
    if to_download:
        t0 = time.perf_counter()

        def _dl_one(entry: tuple[str, dict[str, Any]]) -> tuple[str, os.stat_result]:
            rel_posix, rf = entry
            dst = out_dir / rel_posix
            drive.download_file(str(rf["id"]), dst)
            return rel_posix, dst.stat()

        with ThreadPoolExecutor(max_workers=min(8, len(to_download))) as ex:
            futs = [ex.submit(_dl_one, entry) for entry in to_download]
            for f in as_completed(futs):
                rel_posix, st = f.result()
                uploaded_sig[rel_posix] = (st.st_mtime_ns, st.st_size)
                res_n += 1
                res_bytes += st.st_size
        dt_dl = time.perf_counter() - t0
        if timer is not None:
            timer.record("resume_download", dt_dl)
        if not quiet:
            _cprint(
                f"[Resume] Restored {res_n} file(s) ({res_bytes / 1024:.1f} KiB) in {dt_dl:.1f}s "
                f"(parallel x8, recursive, skipped {len(remote_entries) - len(to_download)} logs/up-to-date)"
            )

    if stats_out is not None:
        stats_out.clear()
        stats_out.update(
            {
                "reused": bool(reused_run),
                "run_id": run_id,
                "restored_files": int(res_n),
                "restored_bytes": int(res_bytes),
                "dt_s": round(float(dt_dl), 2),
                "skipped_files": int(len(remote_entries) - len(to_download)),
            }
        )

    return run_id, run_remote_fid, out_dir, uploaded_sig


class DriveSyncThread:
    """Background recursive incremental parallel uploader with silent ENOENT handling for finished `.partial.jsonl`."""

    def __init__(
        self,
        drive: PureDriveV3,
        *,
        out_dir: Path,
        run_id: str,
        run_remote_fid: str,
        uploaded_sig: dict[str, tuple[int, int]],
        interval_sec: int = 45,
    ) -> None:
        self._drive = drive
        self._out_dir = out_dir
        self._run_id = run_id
        self._run_remote_fid = run_remote_fid
        self._uploaded_sig = uploaded_sig
        self._interval_sec = max(5, int(interval_sec))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thr.start()

    def sync_once(self) -> None:
        cands: list[tuple[Path, str, tuple[str, ...], str]] = []
        skip_dirs = {"__pycache__", ".git", ".tmp", "_vr_state"}
        try:
            for p in self._out_dir.rglob("*"):
                if not p.is_file():
                    continue
                try:
                    rel = p.relative_to(self._out_dir)
                except ValueError:
                    continue
                parts = rel.parts
                if any(part in skip_dirs or part.endswith(".tmp") for part in parts[:-1]):
                    continue
                if p.name.endswith(".tmp") or ".tmp." in p.name:
                    continue
                if p.suffix in (".json", ".jsonl", ".md", ".log") or p.name.endswith(".partial.jsonl"):
                    cands.append((p, rel.as_posix(), parts[:-1], p.name))
        except FileNotFoundError:
            pass

        vr_state = self._out_dir / "_vr_state" / self._run_id
        if vr_state.is_dir():
            try:
                for fp in vr_state.iterdir():
                    if fp.is_file() and (
                        fp.name in ("perf_probe.md", "perf_ticket.json") or fp.suffix == ".log"
                    ):
                        rname = f"vr_{fp.name}" if fp.suffix == ".log" else fp.name
                        cands.append((fp, rname, (), rname))
            except FileNotFoundError:
                pass

        dirty: list[tuple[Path, str, tuple[str, ...], str, tuple[int, int]]] = []
        with self._lock:
            for fp, sig_key, parent_parts, rname in cands:
                try:
                    st = fp.stat()
                except FileNotFoundError:
                    continue
                sig = (st.st_mtime_ns, st.st_size)
                if self._uploaded_sig.get(sig_key) != sig:
                    dirty.append((fp, sig_key, parent_parts, rname, sig))
        if not dirty:
            return

        def _up_one(item: tuple[Path, str, tuple[str, ...], str, tuple[int, int]]) -> None:
            fp, sig_key, parent_parts, rname, sig = item
            try:
                parent_fid = (
                    self._drive.ensure_subpath(self._run_remote_fid, parent_parts)
                    if parent_parts
                    else self._run_remote_fid
                )
                self._drive.upload_or_update(parent_fid, fp, remote_name=rname)
                with self._lock:
                    self._uploaded_sig[sig_key] = sig
            except FileNotFoundError:
                return
            except Exception as exc:
                print(f"[DriveSync] warn uploading {sig_key}: {exc}", flush=True)

        with ThreadPoolExecutor(max_workers=min(6, len(dirty))) as ex:
            for f in as_completed([ex.submit(_up_one, it) for it in dirty]):
                f.result()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_sec):
            self.sync_once()

    def stop_and_flush(self) -> None:
        self._stop.set()
        self._thr.join(timeout=5.0)
        self.sync_once()


__all__ = [
    "DriveSyncThread",
    "PureDriveV3",
    "resume_from_drive",
]
