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
from typing import Any, Callable, Iterable, Sequence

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
