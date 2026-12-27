"""Item-level atomic JSONL partial checkpointing for cross-pod / deadline-safe eval resume.

Workers append completed sample results to `<target>.partial.jsonl` (fsynced atomically)
tagged with a `config_sig` header. On restart or cross-machine handoff (via `vr-sync
push-partial`), `load_partial_records()` merges matching records across local + fallback
search directories, skipping any stale records whose signature does not match.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterable, Sequence, TextIO

PARTIAL_EXT = ".partial.jsonl"


def partial_path_for(target_json_path: str | os.PathLike[str]) -> str:
    """Return canonical `<stem>.partial.jsonl` sidecar path for a target result JSON file."""
    p = str(target_json_path)
    if p.endswith(PARTIAL_EXT):
        return p
    if p.endswith(".json"):
        return p[:-5] + PARTIAL_EXT
    return p + PARTIAL_EXT


def _is_invalidated_dir(d: str) -> bool:
    return os.path.isfile(os.path.join(d, "INVALIDATED.json"))


def iter_partial_search_dirs(
    target_path: str | os.PathLike[str],
    extra_dirs: Iterable[str | os.PathLike[str]] = (),
    *,
    results_root: str | os.PathLike[str] | None = None,
    partial_root: str | os.PathLike[str] | None = None,
    sub_name: str = "",
    skip_invalidated: bool = True,
) -> list[str]:
    """Return deduplicated candidate directories to search for matching partial checkpoints.

    Primary directory comes first, followed by explicit `extra_dirs`, `partial_root`, and
    newest-first sibling run dirs under `results_root` (skipping `INVALIDATED.json` dirs).
    """
    out: list[str] = []
    seen: set[str] = set()
    primary = os.path.dirname(os.path.abspath(str(target_path)))

    def _add(d: str, *, allow_invalidated: bool = False) -> None:
        if not d or not os.path.isdir(d):
            return
        if skip_invalidated and (not allow_invalidated) and _is_invalidated_dir(d):
            return
        norm = os.path.normcase(os.path.realpath(d))
        if norm not in seen:
            seen.add(norm)
            out.append(d)

    _add(primary, allow_invalidated=True)
    for x in extra_dirs:
        if x:
            _add(os.path.abspath(str(x)))
    if partial_root and os.path.isdir(str(partial_root)):
        pr = os.path.abspath(str(partial_root))
        _add(pr)
        for root_d, _dirs, _files in os.walk(pr):
            _add(root_d)
    if results_root and os.path.isdir(str(results_root)):
        rr = os.path.abspath(str(results_root))
        try:
            entries = sorted(os.listdir(rr), reverse=True)
        except OSError:
            entries = []
        for ent in entries:
            cand = os.path.join(rr, ent)
            if not os.path.isdir(cand):
                continue
            if skip_invalidated and _is_invalidated_dir(cand):
                continue
            if sub_name:
                sub = os.path.join(cand, sub_name)
                if os.path.isdir(sub):
                    _add(sub)
            _add(cand)
    return out


def load_partial_records(
    target_json_path: str | os.PathLike[str],
    *,
    config_sig: str | None = None,
    id_field: str = "id",
    sig_field: str | None = None,
    extra_dirs: Iterable[str | os.PathLike[str]] = (),
    results_root: str | os.PathLike[str] | None = None,
    partial_root: str | os.PathLike[str] | None = None,
    sub_name: str = "",
    valid_keys: set[str] | Sequence[str] | None = None,
    validator: Callable[[dict[str, Any]], bool] | None = None,
    cross_dir_validator: Callable[[dict[str, Any]], bool] | None = None,
    return_local_keys: bool = False,
) -> dict[str, dict[str, Any]] | tuple[dict[str, dict[str, Any]], set[str]]:
    """Load valid partial records matching `config_sig` across local & fallback search dirs.

    Supports both header-scoped (`_partial_header`) and per-row (`sig` / `_config_sig`) formats,
    tolerates truncated trailing JSON lines, skips `INVALIDATED.json` dirs, and optionally
    returns `(merged, local_keys)` when `return_local_keys=True`.
    """
    sidecar = partial_path_for(target_json_path)
    fname = os.path.basename(sidecar)
    primary_norm = os.path.normcase(os.path.realpath(os.path.dirname(os.path.abspath(sidecar))))
    merged: dict[str, dict[str, Any]] = {}
    local_keys: set[str] = set()
    allowed_keys = {str(k) for k in valid_keys} if valid_keys is not None else None

    dirs = iter_partial_search_dirs(
        sidecar,
        extra_dirs=extra_dirs,
        results_root=results_root,
        partial_root=partial_root,
        sub_name=sub_name,
    )
    # Search fallback dirs first so the primary local file overrides older copies
    for d in reversed(dirs):
        cand = os.path.join(d, fname)
        if not os.path.isfile(cand):
            continue
        is_primary = os.path.normcase(os.path.realpath(d)) == primary_norm
        try:
            with open(cand, encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    ln = raw.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("_partial_header"):
                        file_sig = str(obj.get("config_sig") or "")
                        if config_sig is not None and file_sig and file_sig != str(config_sig):
                            break
                        continue
                    rec_sig = (
                        obj.get(sig_field)
                        if sig_field is not None
                        else (obj.get("_config_sig") if "_config_sig" in obj else obj.get("sig"))
                    )
                    if config_sig is not None and rec_sig is not None and str(rec_sig) != str(config_sig):
                        continue
                    if validator is not None and not validator(obj):
                        continue
                    if (not is_primary) and cross_dir_validator is not None and not cross_dir_validator(obj):
                        continue
                    key = obj.get(id_field)
                    if key is None:
                        continue
                    k_str = str(key)
                    if allowed_keys is not None and k_str not in allowed_keys:
                        continue
                    merged[k_str] = obj
                    if is_primary:
                        local_keys.add(k_str)
        except OSError:
            continue
    if return_local_keys:
        return merged, local_keys
    return merged


def _existing_header_sig(sidecar: str) -> str | None:
    """Return `config_sig` from the first `_partial_header` line of `sidecar`, or None if absent."""
    if not os.path.isfile(sidecar):
        return None
    try:
        with open(sidecar, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                ln = raw.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except ValueError:
                    return None
                if isinstance(obj, dict) and obj.get("_partial_header"):
                    return str(obj.get("config_sig") or "")
                return None
    except OSError:
        return None
    return None


def append_partial_records(
    target_json_path: str | os.PathLike[str],
    records: Iterable[dict[str, Any]],
    *,
    config_sig: str | None = None,
    sig_field: str | None = None,
    write_header: bool = True,
    fsync: bool = True,
    publisher: Callable[[Path], Any] | None = None,
) -> str:
    """Append item records to `<target>.partial.jsonl` (fsynced atomically) with optional publish hook.

    Hardened against two real crash/resume hazards:
      1. Stale `config_sig` header mismatch: if an existing sidecar carries a different `_partial_header`
         signature, reset it cleanly before writing the new header so new records are never hidden behind
         a stale header!
      2. Mid-line crash tail without trailing newline: if the existing file does not end with `\\n`,
         emit a leading `\\n` before appending so the new JSON record is never glued onto a truncated line.
    """
    sidecar = partial_path_for(target_json_path)
    parent = os.path.dirname(os.path.abspath(sidecar))
    if parent:
        os.makedirs(parent, exist_ok=True)

    # Reset stale sidecar if its header belongs to a different config_sig
    stale_reset = False
    if write_header and config_sig is not None and sig_field is None and os.path.isfile(sidecar):
        prev_sig = _existing_header_sig(sidecar)
        if prev_sig is not None and prev_sig != str(config_sig):
            stale_reset = True

    exists_nonempty = (not stale_reset) and os.path.exists(sidecar) and os.path.getsize(sidecar) > 0
    need_header = write_header and (not exists_nonempty)
    recs = list(records)
    if not recs and not need_header:
        return sidecar

    need_leading_nl = False
    if exists_nonempty:
        try:
            with open(sidecar, "rb") as rfh:
                rfh.seek(-1, os.SEEK_END)
                if rfh.read(1) != b"\n":
                    need_leading_nl = True
        except OSError:
            pass

    mode = "w" if stale_reset else "a"
    with open(sidecar, mode, encoding="utf-8", newline="\n") as fh:
        if need_leading_nl:
            fh.write("\n")
        if need_header and config_sig is not None and sig_field is None:
            fh.write(json.dumps({"_partial_header": True, "config_sig": str(config_sig)}, ensure_ascii=False) + "\n")
        for rec in recs:
            out_rec = dict(rec)
            if sig_field is not None and config_sig is not None and sig_field not in out_rec:
                out_rec[sig_field] = str(config_sig)
            fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
        fh.flush()
        if fsync:
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
    if publisher is not None:
        try:
            publisher(Path(sidecar))
        except Exception:
            pass
    return sidecar


class PartialAppendSession:
    """Thread-safe buffered JSONL sidecar session with once-on-open header check & coalesced fsync.

    Eliminates per-item 3x `open()/close()` + `os.fsync()` storms:
      - Checks/resets stale `config_sig` header and repairs missing trailing `\\n` ONCE on open.
      - Keeps a single persistent open file handle guarded by a `threading.Lock`.
      - Immediately `flush()`es every written line into OS pagecache (survives Python crash/OOM/SIGKILL).
      - Coalesces `os.fsync()` to at most once every `fsync_interval_s` (default 5.0s) or every
        `fsync_batch_n` (default 32) records, plus unconditionally on `flush_sync()` / `close()` / `__exit__`.
    """

    def __init__(
        self,
        target_json_path: str | os.PathLike[str],
        *,
        config_sig: str | None = None,
        sig_field: str | None = None,
        write_header: bool = True,
        fsync: bool = True,
        fsync_interval_s: float = 5.0,
        fsync_batch_n: int = 256,
        publisher: Callable[[Path], Any] | None = None,
        exact_path: bool = False,
    ) -> None:
        self.sidecar = str(target_json_path) if exact_path else partial_path_for(target_json_path)
        self._config_sig = config_sig
        self._sig_field = sig_field
        self._write_header = bool(write_header)
        self._fsync = bool(fsync)
        self._fsync_interval_s = max(0.0, float(fsync_interval_s))
        self._fsync_batch_n = max(1, int(fsync_batch_n))
        self._publisher = publisher
        self._lock = threading.Lock()
        self._fh: TextIO | None = None
        self._since_fsync: int = 0
        self._last_fsync_t: float = time.monotonic()
        self._async_fsync_inflight: bool = False
        self._closed: bool = False

    def _ensure_open_locked(self) -> TextIO:
        if self._fh is not None and not self._fh.closed:
            return self._fh
        parent = os.path.dirname(os.path.abspath(self.sidecar))
        if parent:
            os.makedirs(parent, exist_ok=True)

        stale_reset = False
        if (
            self._write_header
            and self._config_sig is not None
            and self._sig_field is None
            and os.path.isfile(self.sidecar)
        ):
            prev_sig = _existing_header_sig(self.sidecar)
            if prev_sig is not None and prev_sig != str(self._config_sig):
                stale_reset = True

        exists_nonempty = (
            (not stale_reset)
            and os.path.exists(self.sidecar)
            and os.path.getsize(self.sidecar) > 0
        )
        need_header = self._write_header and (not exists_nonempty)
        need_leading_nl = False
        if exists_nonempty:
            try:
                with open(self.sidecar, "rb") as rfh:
                    rfh.seek(-1, os.SEEK_END)
                    if rfh.read(1) != b"\n":
                        need_leading_nl = True
            except OSError:
                pass

        mode = "w" if stale_reset else "a"
        fh = open(self.sidecar, mode, encoding="utf-8", newline="\n")
        if need_leading_nl:
            fh.write("\n")
        if need_header and self._config_sig is not None and self._sig_field is None:
            fh.write(
                json.dumps({"_partial_header": True, "config_sig": str(self._config_sig)}, ensure_ascii=False)
                + "\n"
            )
            fh.flush()
        self._fh = fh
        self._last_fsync_t = time.monotonic()
        return fh

    def _maybe_fsync_locked(self, *, force: bool = False) -> None:
        if not self._fsync or self._fh is None or self._fh.closed:
            return
        now = time.monotonic()
        due = force or self._since_fsync >= self._fsync_batch_n or (
            self._since_fsync > 0 and (now - self._last_fsync_t) >= self._fsync_interval_s
        )
        if not due:
            return
        self._since_fsync = 0
        self._last_fsync_t = now
        if force:
            try:
                os.fsync(self._fh.fileno())
            except OSError:
                pass
            return
        # Periodic non-forced fsync runs asynchronously so heavy background model downloads on a
        # shared ext4/overlayfs journal never stall the main GPU eval thread (was 45s+ on Colab!).
        if self._async_fsync_inflight:
            return
        try:
            fd_dup = os.dup(self._fh.fileno())
        except OSError:
            return
        self._async_fsync_inflight = True

        def _bg_fsync(fd: int) -> None:
            try:
                os.fsync(fd)
            except OSError:
                pass
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
                with self._lock:
                    self._async_fsync_inflight = False

        threading.Thread(
            target=_bg_fsync,
            args=(fd_dup,),
            name="vr-partial-fsync",
            daemon=True,
        ).start()

    def append(self, record: dict[str, Any]) -> str:
        """Append one record (immediately flushed to OS pagecache; coalesced fsync)."""
        return self.append_batch((record,))

    def append_batch(self, records: Iterable[dict[str, Any]]) -> str:
        """Append a batch of records under one lock acquisition (flushed immediately; coalesced fsync)."""
        recs = list(records)
        if not recs:
            return self.sidecar
        with self._lock:
            if self._closed:
                raise RuntimeError(f"PartialAppendSession({self.sidecar!r}) is already closed")
            fh = self._ensure_open_locked()
            lines: list[str] = []
            for rec in recs:
                out_rec = dict(rec)
                if self._sig_field is not None and self._config_sig is not None and self._sig_field not in out_rec:
                    out_rec[self._sig_field] = str(self._config_sig)
                lines.append(json.dumps(out_rec, ensure_ascii=False) + "\n")
            fh.write("".join(lines))
            fh.flush()
            self._since_fsync += len(recs)
            self._maybe_fsync_locked(force=False)
        if self._publisher is not None:
            try:
                self._publisher(Path(self.sidecar))
            except Exception:
                pass
        return self.sidecar

    def flush_sync(self) -> None:
        """Unconditionally flush and `os.fsync()` the open sidecar file handle."""
        with self._lock:
            if self._fh is not None and not self._fh.closed:
                try:
                    self._fh.flush()
                except OSError:
                    pass
                self._maybe_fsync_locked(force=True)

    def close(self) -> None:
        """Flush, fsync, and close the persistent file handle idempotently."""
        with self._lock:
            self._closed = True
            fh = self._fh
            self._fh = None
            if fh is not None and not fh.closed:
                try:
                    fh.flush()
                    if self._fsync:
                        try:
                            os.fsync(fh.fileno())
                        except OSError:
                            pass
                except OSError:
                    pass
                finally:
                    try:
                        fh.close()
                    except OSError:
                        pass
            self._since_fsync = 0

    def __enter__(self) -> "PartialAppendSession":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def cleanup_partial(target_json_path: str | os.PathLike[str]) -> bool:
    """Remove `<target>.partial.jsonl` after the final complete result JSON is written."""
    sidecar = Path(partial_path_for(target_json_path))
    try:
        if sidecar.exists():
            sidecar.unlink()
            return True
    except OSError:
        pass
    return False
