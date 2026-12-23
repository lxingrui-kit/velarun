"""Default-on item-level resumable evaluation runner with automatic partial heartbeat & P1 guard.

Eliminates boilerplate so every eval script gets:
  1. **Local item-level resume ON by default**: every completed item is atomically appended and
     `fsync`ed to `<target>.partial.jsonl` (tagged with `config_sig`). Hot-reloading code or
     restarting after crash/preemption recovers 100% of locally completed items without losing one.
  2. **Background partial heartbeat push ON by default**: even standalone Python scripts (not run
     via `run.sh`) periodically push changed `<target>.partial.jsonl` checkpoints to the configured
     store / repository and flush once on exit/interrupt.
  3. **Strict P1 guard on opt-out**: setting `item_resume=False` or `partial_heartbeat=False`
     requires a non-empty `disable_reason` (explicit user approval), emits a yellow `[P1]` warning
     at BOTH startup and completion, and reports the opt-out to `AutoProf` as a P1 ticket.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

from velarun.logging import term
from velarun.pipeline.checkpoint import (
    append_partial_records,
    cleanup_partial,
    iter_partial_search_dirs,
    load_partial_records,
    partial_path_for,
)
from velarun.worker.io import atomic_write_json


_LAST_RESUMABLE_HB_TS: float = 0.0


def _emit_resumable_step_hb(phase: str, done_n: int, total_n: int, t0: float, resumed_n: int) -> None:
    global _LAST_RESUMABLE_HB_TS
    if total_n <= 0:
        return
    now = time.monotonic()
    _LAST_RESUMABLE_HB_TS = now
    new_done = max(0, done_n - resumed_n)
    el = max(1e-6, now - t0)
    spd = (el / new_done) if new_done > 0 else 0.0
    rem = max(0, total_n - done_n)
    eta_m = (rem * spd) / 60.0 if spd > 0 else 0.0
    print(
        f"[step-hb] phase={phase} done={done_n}/{total_n} spd={spd:.2f}s/item eta={eta_m:.1f}m",
        flush=True,
    )


def _default_partial_push(sidecar_path: Path) -> bool:
    """Best-effort push of `<target>.partial.jsonl` to configured store/uploader/git."""
    if not sidecar_path.is_file():
        return False
    try:
        from velarun.storage.ckpt_push import CkptPusher

        pusher = CkptPusher()
        if pusher.enabled():
            rel = pusher.rel_of(str(sidecar_path))
            if not rel.startswith(".."):
                if pusher.enqueue_file(rel):
                    return True
    except Exception:
        pass

    # Fallback: push via DualTrackSync if a store or git push is explicitly configured
    has_target = bool(
        (os.environ.get("VR_STORE_DIR") or "").strip()
        or (os.environ.get("VR_GIT_PUSH_PARTIAL") or "").strip() == "1"
    )
    if not has_target:
        return False
    try:
        from velarun.storage.sync import DualTrackSync, SyncConfig

        sync = DualTrackSync(SyncConfig())
        rc = sync.cmd_push_partial(
            dirs=[str(sidecar_path.parent)],
            run_id=os.environ.get("VR_RUN_ID") or "partial-hb",
            stage="partial-heartbeat",
        )
        return rc == 0
    except Exception:
        return False


class PartialHeartbeatThread:
    """Daemon thread periodically pushing changed `<target>.partial.jsonl` checkpoints."""

    def __init__(
        self,
        target_json_path: str | os.PathLike[str],
        *,
        interval_s: float | None = None,
        push_fn: Callable[[Path], Any] | None = None,
    ) -> None:
        self.sidecar = Path(partial_path_for(target_json_path))
        env_iv = os.environ.get("VR_PARTIAL_HEARTBEAT_S")
        default_iv = float(env_iv) if (env_iv and env_iv.strip()) else 300.0
        self.interval_s = max(0.05, float(default_iv if interval_s is None else interval_s))
        self._push_fn = push_fn or _default_partial_push
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_sig: tuple[int, int] | None = None
        self.push_count: int = 0

    def _file_sig(self) -> tuple[int, int] | None:
        try:
            st = self.sidecar.stat()
            return (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return None

    def flush_now(self, *, force: bool = False) -> bool:
        """Push sidecar immediately if it exists and changed since last push."""
        sig = self._file_sig()
        if sig is None:
            return False
        if (not force) and sig == self._last_sig:
            return False
        try:
            res = self._push_fn(self.sidecar)
            if res is not False:
                self._last_sig = sig
                self.push_count += 1
                return True
        except Exception:
            pass
        return False

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.flush_now()

    def start(self) -> "PartialHeartbeatThread":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._loop, name="vr-partial-hb", daemon=True)
        self._thread.start()
        return self

    def stop(self, *, final_flush: bool = True) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._thread = None
        if final_flush:
            self.flush_now()

    def __enter__(self) -> "PartialHeartbeatThread":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop(final_flush=True)


def _default_item_id(item: Any, idx: int, id_field: str) -> str:
    if isinstance(item, dict) and id_field in item:
        return str(item[id_field])
    return str(idx)


def _record_resume_metric(payload: dict[str, Any]) -> None:
    try:
        from velarun.profiler.autoprof import record_metric

        record_metric("resume", payload)
    except Exception:
        pass


def _load_completed_json_records(
    target_json_path: str | os.PathLike[str],
    *,
    config_sig: str,
    id_field: str = "id",
    valid_keys: set[str] | None = None,
    extra_dirs: Sequence[str | os.PathLike[str]] = (),
    results_root: str | os.PathLike[str] | None = None,
    partial_root: str | os.PathLike[str] | None = None,
    sub_name: str = "",
) -> dict[str, dict[str, Any]]:
    """Recover records from already-completed `<target>.json` summaries matching `config_sig`.

    Fixes the blind spot where `cleanup_partial()` deletes `<target>.partial.jsonl` after an arm
    completes, causing a subsequent restart in the same (or restored) directory to re-run already
    finished arms from scratch.
    """
    fname = os.path.basename(str(target_json_path))
    if not fname:
        return {}
    dirs = iter_partial_search_dirs(
        target_json_path,
        extra_dirs=extra_dirs,
        results_root=results_root,
        partial_root=partial_root,
        sub_name=sub_name,
    )
    recovered: dict[str, dict[str, Any]] = {}
    for d in reversed(dirs):
        cand = os.path.join(d, fname)
        if not os.path.isfile(cand):
            continue
        try:
            with open(cand, encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        doc_sig = str(doc.get("config_sig") or doc.get("sig") or "")
        if config_sig and doc_sig != str(config_sig):
            continue
        recs = doc.get("records")
        if not isinstance(recs, list):
            continue
        for rec in recs:
            if not isinstance(rec, dict) or id_field not in rec:
                continue
            k = str(rec[id_field])
            if valid_keys is not None and k not in valid_keys:
                continue
            recovered[k] = dict(rec)
    return recovered


def run_resumable_eval(
    items: Sequence[Any],
    target_json_path: str | os.PathLike[str],
    run_fn: Callable[[list[Any], Callable[[dict[str, Any]], None]], Any],
    *,
    config_sig: str,
    id_field: str = "id",
    id_fn: Callable[[Any], str] | None = None,
    finalize_fn: Callable[[dict[str, dict[str, Any]]], dict[str, Any]] | None = None,
    extra_dirs: Sequence[str | os.PathLike[str]] = (),
    results_root: str | os.PathLike[str] | None = None,
    partial_root: str | os.PathLike[str] | None = None,
    sub_name: str = "",
    item_resume: bool = True,
    partial_heartbeat: bool = True,
    disable_reason: str = "",
    heartbeat_interval_s: float | None = None,
    heartbeat_push_fn: Callable[[Path], Any] | None = None,
    clean_console: bool = True,
    phase: str = "eval",
) -> dict[str, Any]:
    """Run an evaluation with default-on local item resume + background partial heartbeat push.

    Disabling either `item_resume` or `partial_heartbeat` is strictly guarded:
      - Requires explicit user instruction (`disable_reason` must be non-empty, else `ValueError`).
      - Emits a `[P1]` warning at BOTH startup and completion, and reports a P1 ticket to `AutoProf`.
    """
    disabled_parts: list[str] = []
    if not item_resume:
        disabled_parts.append("item_resume=False")
    if not partial_heartbeat:
        disabled_parts.append("partial_heartbeat=False")

    reason_clean = str(disable_reason or "").strip()
    if disabled_parts and not reason_clean:
        raise ValueError(
            f"Refusing to disable {', '.join(disabled_parts)} without explicit user approval: "
            "pass a non-empty `disable_reason` explaining why the user requested disabling resume/heartbeat."
        )

    if clean_console:
        term.install_clean_console()

    if disabled_parts:
        term.p1(
            "resume",
            f"phase={phase} disabled ({', '.join(disabled_parts)}); user reason={reason_clean!r} — "
            "in-flight progress will NOT be protected across hot-reloads/preemptions",
        )

    all_items = list(items)
    if len(all_items) > 1:
        from velarun.worker.batch_client import verify_scheduler_handshake

        verify_scheduler_handshake(require_eval_ctrl=False, context=f"run_resumable_eval({phase})")
    keyed_items: list[tuple[str, Any]] = [
        (str(id_fn(it)) if id_fn is not None else _default_item_id(it, i, id_field), it)
        for i, it in enumerate(all_items)
    ]
    valid_keys = {k for k, _ in keyed_items}

    done_map: dict[str, dict[str, Any]] = {}
    if item_resume:
        completed_prev = _load_completed_json_records(
            target_json_path,
            config_sig=config_sig,
            id_field=id_field,
            valid_keys=valid_keys,
            extra_dirs=extra_dirs,
            results_root=results_root,
            partial_root=partial_root,
            sub_name=sub_name,
        )
        if completed_prev:
            done_map.update(completed_prev)
        loaded = load_partial_records(
            target_json_path,
            config_sig=config_sig,
            id_field=id_field,
            extra_dirs=extra_dirs,
            results_root=results_root,
            partial_root=partial_root,
            sub_name=sub_name,
            valid_keys=valid_keys,
        )
        assert isinstance(loaded, dict)
        done_map.update(loaded)
        if done_map:
            if len(done_map) >= len(all_items):
                term.ok(
                    "resume",
                    f"phase={phase} already complete ({len(done_map)}/{len(all_items)}, sig={config_sig}) — skipping",
                )
            else:
                term.ok("resume", f"phase={phase} recovered {len(done_map)}/{len(all_items)} items (sig={config_sig})")

    pending_items = [it for k, it in keyed_items if k not in done_map]
    resumed_count = len(done_map)
    total_count = len(all_items)
    hb_pushes = 0
    _t_eval_start = time.monotonic()
    _last_hb_emit = [0.0]

    if pending_items and total_count > 0:
        _emit_resumable_step_hb(phase, resumed_count, total_count, _t_eval_start, resumed_count)
        _last_hb_emit[0] = time.monotonic()

    def _emit_record(rec: dict[str, Any]) -> None:
        if id_field not in rec:
            raise KeyError(f"Emitted record missing id_field={id_field!r}: {rec!r}")
        k = str(rec[id_field])
        done_map[k] = dict(rec)
        if item_resume:
            append_partial_records(target_json_path, [rec], config_sig=config_sig, fsync=True)
        cur_done = len(done_map)
        now_m = time.monotonic()
        if total_count > 0 and (
            cur_done == total_count
            or cur_done == resumed_count + 1
            or (now_m - _last_hb_emit[0]) >= 5.0
        ):
            _emit_resumable_step_hb(phase, cur_done, total_count, _t_eval_start, resumed_count)
            _last_hb_emit[0] = now_m

    hb: PartialHeartbeatThread | None = None
    if partial_heartbeat and item_resume and pending_items:
        hb = PartialHeartbeatThread(
            target_json_path,
            interval_s=heartbeat_interval_s,
            push_fn=heartbeat_push_fn,
        )
        hb.start()

    try:
        if pending_items:
            run_fn(pending_items, _emit_record)
    finally:
        if hb is not None:
            hb.stop(final_flush=True)
            hb_pushes = hb.push_count
        _record_resume_metric(
            {
                "phase": phase,
                "item_resume": bool(item_resume),
                "partial_heartbeat": bool(partial_heartbeat),
                "disable_reason": reason_clean,
                "total_items": len(all_items),
                "resumed_items": resumed_count,
                "completed_items": len(done_map),
                "heartbeat_pushes": hb_pushes,
            }
        )
        if disabled_parts:
            term.p1(
                "resume",
                f"phase={phase} finished with {', '.join(disabled_parts)} (reason={reason_clean!r})",
            )

    if finalize_fn is not None:
        summary = finalize_fn(done_map)
    else:
        ordered_records = [done_map[k] for k, _ in keyed_items if k in done_map]
        summary = {
            "phase": phase,
            "config_sig": config_sig,
            "n_total": len(all_items),
            "n_done": len(ordered_records),
            "records": ordered_records,
        }

    atomic_write_json(str(target_json_path), summary)
    if item_resume and len(done_map) >= len(all_items):
        cleanup_partial(target_json_path)
    return summary
