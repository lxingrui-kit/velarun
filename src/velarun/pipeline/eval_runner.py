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

from dataclasses import dataclass, field
import gc
import inspect
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Sequence

from velarun.logging import runlog as _rl, term
from velarun.pipeline.checkpoint import (
    PartialAppendSession,
    append_partial_records,
    cleanup_partial,
    iter_partial_search_dirs,
    load_partial_records,
    partial_path_for,
)
from velarun._primitives import atomic_write_json
from velarun.worker.batch_client import register_progress_sink, unregister_progress_sink


_LAST_RESUMABLE_HB_TS: float = 0.0
_RESUMABLE_STATE_LOCK = threading.Lock()
_ACTIVE_RESUMABLE_DEPTH: int = 0
_ACTIVE_RESUMABLE_STACK: list[dict[str, Any]] = []


def is_resumable_eval_active() -> bool:
    """Return True while `run_resumable_eval` currently owns `[step-hb]` in this process."""
    return _ACTIVE_RESUMABLE_DEPTH > 0


def _sanitize_sub_unit(unit: str | None) -> str:
    clean = "".join(ch for ch in str(unit or "").strip() if ch.isalnum() or ch in ("_", "-"))
    return clean[:12] or "sub"


def update_resumable_sub_progress(
    *,
    inner_phase: str = "",
    inner_done: int = 0,
    inner_total: int = 0,
    inner_initial: int = 0,
    dynamic_total: bool = False,
    sub_unit: str = "",
    gen_tokens: int = 0,
    decode_steps: int = 0,
    tokens_per_sec: float = 0.0,
) -> dict[str, Any] | None:
    """Relay live inner engine progress (e.g. multi-round `on_finish_next` or deferred-emit sub-batches)
    into the active `run_resumable_eval` context without clobbering the outer global `(done/total)`.

    Returns a compact dict describing the effective sub-progress visible to the scheduler, or `None`
    if no `run_resumable_eval` session is active.
    """
    with _RESUMABLE_STATE_LOCK:
        if not _ACTIVE_RESUMABLE_STACK:
            return None
        ctx = _ACTIVE_RESUMABLE_STACK[-1]
    lock = ctx["lock"]
    now_m = time.monotonic()
    with lock:
        cur_done = int(ctx["get_done"]())
        if int(gen_tokens or 0) > 0:
            ctx["gen_tokens"] = max(int(ctx.get("gen_tokens") or 0), int(gen_tokens))
        if int(decode_steps or 0) > 0:
            ctx["decode_steps"] = max(int(ctx.get("decode_steps") or 0), int(decode_steps))
        if float(tokens_per_sec or 0.0) > 0.0:
            ctx["tps"] = float(tokens_per_sec)

        if not bool(ctx.get("sub_explicit", False)):
            ph_s = str(inner_phase or "")
            prev_ph = str(ctx.get("auto_inner_phase") or "")
            in_new = max(0, int(inner_done or 0) - max(0, int(inner_initial or 0)))
            in_tot_new = max(0, int(inner_total or 0) - max(0, int(inner_initial or 0)))
            prev_in_new = int(ctx.get("auto_inner_last_done") or 0)
            if (ph_s and prev_ph and ph_s != prev_ph) or (in_new < prev_in_new) or (not ctx.get("auto_inner_started")):
                ctx["auto_inner_phase"] = ph_s
                ctx["auto_inner_started"] = now_m
                ctx["auto_outer_base_done"] = cur_done
                ctx["gen_tokens"] = max(0, int(gen_tokens or 0))
                ctx["decode_steps"] = max(0, int(decode_steps or 0))
                if not bool(dynamic_total):
                    ctx["sub_done"] = 0
                    ctx["sub_total"] = 0
                    ctx["sub_open"] = False
            elif ph_s and not prev_ph:
                ctx["auto_inner_phase"] = ph_s
            ctx["auto_inner_last_done"] = in_new

            outer_since = max(0, cur_done - int(ctx.get("auto_outer_base_done") or 0))
            inner_el = max(0.0, now_m - float(ctx.get("auto_inner_started") or now_m))
            if dynamic_total:
                if in_new > 0:
                    ctx["sub_done"] = in_new
                    ctx["sub_total"] = 0
                    ctx["sub_open"] = True
                    ctx["sub_unit"] = _sanitize_sub_unit(sub_unit or "sub")
            elif (in_new > outer_since + 2) or (outer_since == 0 and in_new >= 1 and inner_el >= 10.0):
                ctx["sub_done"] = in_new
                ctx["sub_total"] = in_tot_new if in_tot_new >= in_new else 0
                ctx["sub_open"] = False
                ctx["sub_unit"] = _sanitize_sub_unit(sub_unit or "sub")
            elif outer_since >= in_new:
                ctx["sub_done"] = 0
                ctx["sub_total"] = 0
                ctx["sub_open"] = False

        return {
            "sub_done": int(ctx.get("sub_done") or 0),
            "sub_total": int(ctx.get("sub_total") or 0),
            "sub_open": bool(ctx.get("sub_open", False)),
            "sub_unit": str(ctx.get("sub_unit") or "sub"),
            "gen_tokens": int(ctx.get("gen_tokens") or 0),
            "decode_steps": int(ctx.get("decode_steps") or 0),
            "tps": float(ctx.get("tps") or 0.0),
        }


def maybe_emit_resumable_keepalive(*, min_silence_s: float = 20.0) -> bool:
    """Emit an outer-total keepalive `[step-hb]` if deferred-emit work stayed silent >= `min_silence_s`.

    Preserves the outer global `(done/total)` denominator (e.g. `475/760`) while surfacing live
    sub-progress (`sub=...`) or live decode telemetry (`gen=... tps=...`) so long multi-round or
    deferred-emit phases never appear frozen at `0/N`.
    """
    with _RESUMABLE_STATE_LOCK:
        if not _ACTIVE_RESUMABLE_STACK:
            return False
        ctx = _ACTIVE_RESUMABLE_STACK[-1]
    lock = ctx["lock"]
    last_hb_ref = ctx["last_hb_ref"]
    now_m = time.monotonic()
    with lock:
        if (now_m - float(last_hb_ref[0])) < float(min_silence_s):
            return False
        cur_done = int(ctx["get_done"]())
        total_n = int(ctx["total"])
        if total_n <= 0:
            return False
        last_hb_ref[0] = now_m
        sub_done = int(ctx.get("sub_done") or 0)
        sub_total = int(ctx.get("sub_total") or 0)
        sub_open = bool(ctx.get("sub_open", False))
        sub_unit = str(ctx.get("sub_unit") or "sub")
        sub_explicit = bool(ctx.get("sub_explicit", False))
        sub_t0 = float(ctx.get("sub_t0") or ctx["t0"])
        gen_tokens = int(ctx.get("gen_tokens") or 0)
        tps = float(ctx.get("tps") or 0.0)
    _emit_resumable_step_hb(
        str(ctx["phase"]),
        cur_done,
        total_n,
        float(ctx["t0"]),
        int(ctx["resumed"]),
        sub_done=sub_done,
        sub_total=sub_total,
        sub_open=sub_open,
        sub_unit=sub_unit,
        sub_explicit=sub_explicit,
        sub_t0=sub_t0,
        gen_tokens=gen_tokens,
        tps=tps,
    )
    return True


def _try_clear_cuda() -> None:
    gc.collect()
    try:
        from velarun.worker.torch_guard import clear_cuda

        clear_cuda()
    except Exception:
        pass


def _emit_resumable_step_hb(
    phase: str,
    done_n: int,
    total_n: int,
    t0: float,
    resumed_n: int,
    *,
    sub_done: int = 0,
    sub_total: int = 0,
    sub_open: bool = False,
    sub_unit: str = "sub",
    sub_explicit: bool = False,
    sub_t0: float | None = None,
    gen_tokens: int = 0,
    tps: float = 0.0,
) -> None:
    global _LAST_RESUMABLE_HB_TS
    if total_n <= 0:
        return
    now = time.monotonic()
    _LAST_RESUMABLE_HB_TS = now
    new_done = max(0, done_n - resumed_n)
    el = max(1e-6, now - t0)
    spd = (el / new_done) if new_done > 0 else 0.0
    rem = max(0, total_n - done_n)
    if spd > 0.0:
        eta_m = (rem * spd) / 60.0
    elif sub_explicit and sub_done > 0 and sub_total > sub_done and not sub_open:
        sub_el = max(1e-6, now - (t0 if sub_t0 is None else float(sub_t0)))
        eta_m = (float(sub_total - sub_done) * (sub_el / float(sub_done))) / 60.0
    else:
        eta_m = 0.0
    extra_parts: list[str] = []
    show_sub = (sub_done > 0) and (done_n < total_n)
    if float(tps) >= 1.0 and (show_sub or new_done == 0):
        extra_parts.append(f"tps={float(tps):.0f}")
    if int(gen_tokens) > 0 and (not show_sub) and new_done == 0 and done_n < total_n:
        extra_parts.append(f"gen={int(gen_tokens)}")
    if show_sub:
        u_s = _sanitize_sub_unit(sub_unit)
        if u_s != "sub":
            extra_parts.append(f"sub_u={u_s}")
        if sub_total > 0 and not sub_open:
            extra_parts.append(f"sub={int(sub_done)}/{int(sub_total)}")
        else:
            extra_parts.append(f"sub={int(sub_done)}+")
    extra_s = (" " + " ".join(extra_parts)) if extra_parts else ""
    _rl.atomic_print(
        f"[step-hb] phase={phase} done={done_n}/{total_n} spd={spd:.2f}s/item eta={eta_m:.1f}m{extra_s}"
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

    # Fallback: push via DualTrackSync with EXPLICIT git/store flags so VR_STORE_DIR never
    # triggers accidental 5-min git add/commit/push, and only upload this specific sidecar!
    want_store = bool((os.environ.get("VR_STORE_DIR") or "").strip())
    want_git = (os.environ.get("VR_GIT_PUSH_PARTIAL") or "").strip() == "1"
    if not (want_store or want_git):
        return False
    try:
        from velarun.storage.sync import DualTrackSync, SyncConfig

        sync = DualTrackSync(SyncConfig())
        rc = sync.cmd_push_partial(
            dirs=[str(sidecar_path.parent)],
            files=[str(sidecar_path)],
            run_id=os.environ.get("VR_RUN_ID") or "partial-hb",
            stage="partial-heartbeat",
            git=want_git,
            store=want_store,
            force=False,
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
        flush_sync_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.sidecar = Path(partial_path_for(target_json_path))
        env_iv = os.environ.get("VR_PARTIAL_HEARTBEAT_S")
        default_iv = float(env_iv) if (env_iv and env_iv.strip()) else 300.0
        self.interval_s = max(0.05, float(default_iv if interval_s is None else interval_s))
        self._push_fn = push_fn or _default_partial_push
        self._flush_sync_fn = flush_sync_fn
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
        """Fsync any buffered writes and push sidecar immediately if changed since last push."""
        if self._flush_sync_fn is not None:
            try:
                self._flush_sync_fn()
            except Exception:
                pass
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


def _load_completed_json_state(
    target_json_path: str | os.PathLike[str],
    *,
    config_sig: str,
    n_expected: int,
    id_field: str = "id",
    valid_keys: set[str] | None = None,
    extra_dirs: Sequence[str | os.PathLike[str]] = (),
    results_root: str | os.PathLike[str] | None = None,
    partial_root: str | os.PathLike[str] | None = None,
    sub_name: str = "",
    is_complete_fn: Callable[[dict[str, Any]], bool] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Recover records OR a completed compact summary from existing `<target>.json` matching `config_sig`.

    Fixes two real restart blind spots:
      1. After `cleanup_partial()` deletes `<target>.partial.jsonl`, records inside `<target>.json`
         are recovered so finished arms are never re-run.
      2. If a custom `finalize_fn` omitted `"records"`, a matching `config_sig` summary with
         `n_done >= n_expected` (or `completed=True` / `is_complete_fn(doc)`) is recognized as
         complete and returned directly instead of re-executing the finished arm!
    """
    fname = os.path.basename(str(target_json_path))
    if not fname:
        return {}, None
    dirs = iter_partial_search_dirs(
        target_json_path,
        extra_dirs=extra_dirs,
        results_root=results_root,
        partial_root=partial_root,
        sub_name=sub_name,
    )
    recovered: dict[str, dict[str, Any]] = {}
    compact_complete: dict[str, Any] | None = None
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
        if isinstance(recs, list):
            for rec in recs:
                if not isinstance(rec, dict) or id_field not in rec:
                    continue
                k = str(rec[id_field])
                if valid_keys is not None and k not in valid_keys:
                    continue
                recovered[k] = dict(rec)
        elif not doc.get("incomplete"):
            try:
                doc_done = int(doc.get("n_done") or 0)
            except (TypeError, ValueError):
                doc_done = 0
            if (
                (n_expected > 0 and doc_done >= n_expected)
                or doc.get("completed") is True
                or (is_complete_fn is not None and bool(is_complete_fn(doc)))
            ):
                compact_complete = doc
    return recovered, compact_complete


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
    allow_partial_finalize: bool = False,
    is_complete_fn: Callable[[dict[str, Any]], bool] | None = None,
    fsync_interval_s: float = 5.0,
    fsync_batch_n: int = 256,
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
    compact_complete: dict[str, Any] | None = None
    if item_resume:
        completed_prev, compact_complete = _load_completed_json_state(
            target_json_path,
            config_sig=config_sig,
            n_expected=len(all_items),
            id_field=id_field,
            valid_keys=valid_keys,
            extra_dirs=extra_dirs,
            results_root=results_root,
            partial_root=partial_root,
            sub_name=sub_name,
            is_complete_fn=is_complete_fn,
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

        # Custom finalize_fn omitted `"records"`, yet summary matches config_sig & n_done >= len(all_items)!
        if compact_complete is not None and not done_map and len(all_items) > 0:
            term.ok(
                "resume",
                f"phase={phase} already complete via compact summary ({len(all_items)}/{len(all_items)}, sig={config_sig}) — skipping",
            )
            _record_resume_metric(
                {
                    "phase": phase,
                    "item_resume": True,
                    "partial_heartbeat": bool(partial_heartbeat),
                    "disable_reason": reason_clean,
                    "total_items": len(all_items),
                    "resumed_items": len(all_items),
                    "completed_items": len(all_items),
                    "heartbeat_pushes": 0,
                }
            )
            return compact_complete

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
    _emit_lock = threading.Lock()

    if pending_items and total_count > 0:
        _emit_resumable_step_hb(phase, resumed_count, total_count, _t_eval_start, resumed_count)
        _last_hb_emit[0] = time.monotonic()

    partial_sess: PartialAppendSession | None = None
    if item_resume and pending_items:
        partial_sess = PartialAppendSession(
            target_json_path,
            config_sig=config_sig,
            fsync=True,
            fsync_interval_s=fsync_interval_s,
            fsync_batch_n=fsync_batch_n,
        )

    _resumable_ctx: dict[str, Any] = {
        "phase": phase,
        "get_done": lambda: len(done_map),
        "total": total_count,
        "resumed": resumed_count,
        "t0": _t_eval_start,
        "last_hb_ref": _last_hb_emit,
        "lock": _emit_lock,
        "sub_explicit": False,
        "sub_done": 0,
        "sub_total": 0,
        "sub_open": False,
        "sub_unit": "sub",
        "sub_t0": _t_eval_start,
        "gen_tokens": 0,
        "decode_steps": 0,
        "tps": 0.0,
        "auto_inner_phase": "",
        "auto_inner_started": 0.0,
        "auto_outer_base_done": resumed_count,
        "auto_inner_last_done": 0,
    }

    def _snapshot_sub_locked() -> dict[str, Any]:
        return {
            "sub_done": int(_resumable_ctx.get("sub_done") or 0),
            "sub_total": int(_resumable_ctx.get("sub_total") or 0),
            "sub_open": bool(_resumable_ctx.get("sub_open", False)),
            "sub_unit": str(_resumable_ctx.get("sub_unit") or "sub"),
            "sub_explicit": bool(_resumable_ctx.get("sub_explicit", False)),
            "sub_t0": float(_resumable_ctx.get("sub_t0") or _t_eval_start),
            "gen_tokens": int(_resumable_ctx.get("gen_tokens") or 0),
            "tps": float(_resumable_ctx.get("tps") or 0.0),
        }

    def _maybe_clear_auto_sub_locked(cur_done_val: int) -> None:
        if _resumable_ctx.get("sub_explicit") or _resumable_ctx.get("sub_open"):
            return
        outer_since = max(0, cur_done_val - int(_resumable_ctx.get("auto_outer_base_done") or 0))
        if outer_since >= int(_resumable_ctx.get("auto_inner_last_done") or 0):
            _resumable_ctx["sub_done"] = 0
            _resumable_ctx["sub_total"] = 0

    def _set_sub_progress(
        done: int,
        total: int = 0,
        *,
        unit: str = "sub",
        open_ended: bool = False,
        force_hb: bool = False,
    ) -> None:
        now_m = time.monotonic()
        snap: dict[str, Any] | None = None
        cur_done = 0
        with _emit_lock:
            if not _resumable_ctx["sub_explicit"]:
                _resumable_ctx["sub_t0"] = now_m
            _resumable_ctx["sub_explicit"] = True
            _resumable_ctx["sub_done"] = max(0, int(done))
            _resumable_ctx["sub_total"] = max(0, int(total))
            _resumable_ctx["sub_open"] = bool(open_ended)
            _resumable_ctx["sub_unit"] = _sanitize_sub_unit(unit)
            cur_done = len(done_map)
            should_hb = total_count > 0 and (
                force_hb or (now_m - _last_hb_emit[0]) >= 5.0
            )
            if should_hb:
                _last_hb_emit[0] = now_m
                snap = _snapshot_sub_locked()
        if snap is not None:
            _emit_resumable_step_hb(phase, cur_done, total_count, _t_eval_start, resumed_count, **snap)

    def _inc_sub_progress(
        delta: int = 1,
        *,
        total: int | None = None,
        unit: str | None = None,
        open_ended: bool | None = None,
        force_hb: bool = False,
    ) -> None:
        now_m = time.monotonic()
        snap: dict[str, Any] | None = None
        cur_done = 0
        with _emit_lock:
            if not _resumable_ctx["sub_explicit"]:
                _resumable_ctx["sub_t0"] = now_m
                _resumable_ctx["sub_done"] = 0
            _resumable_ctx["sub_explicit"] = True
            _resumable_ctx["sub_done"] = max(0, int(_resumable_ctx.get("sub_done") or 0) + int(delta))
            if total is not None:
                _resumable_ctx["sub_total"] = max(0, int(total))
            if unit is not None:
                _resumable_ctx["sub_unit"] = _sanitize_sub_unit(unit)
            if open_ended is not None:
                _resumable_ctx["sub_open"] = bool(open_ended)
            cur_done = len(done_map)
            should_hb = total_count > 0 and (
                force_hb or (now_m - _last_hb_emit[0]) >= 5.0
            )
            if should_hb:
                _last_hb_emit[0] = now_m
                snap = _snapshot_sub_locked()
        if snap is not None:
            _emit_resumable_step_hb(phase, cur_done, total_count, _t_eval_start, resumed_count, **snap)

    def _emit_batch(records: Sequence[dict[str, Any]]) -> None:
        if not records:
            return
        validated: list[tuple[str, dict[str, Any]]] = []
        for rec in records:
            if id_field not in rec:
                raise KeyError(f"Emitted record missing id_field={id_field!r}: {rec!r}")
            validated.append((str(rec[id_field]), dict(rec)))
        if item_resume:
            if partial_sess is not None:
                partial_sess.append_batch([r for _, r in validated])
            else:
                append_partial_records(target_json_path, [r for _, r in validated], config_sig=config_sig, fsync=True)
        snap: dict[str, Any] | None = None
        with _emit_lock:
            for k, r in validated:
                done_map[k] = r
            cur_done = len(done_map)
            _maybe_clear_auto_sub_locked(cur_done)
            now_m = time.monotonic()
            should_hb = total_count > 0 and (
                cur_done == total_count
                or cur_done == resumed_count + len(validated)
                or (now_m - _last_hb_emit[0]) >= 5.0
            )
            if should_hb:
                _last_hb_emit[0] = now_m
                snap = _snapshot_sub_locked()
        if snap is not None:
            _emit_resumable_step_hb(phase, cur_done, total_count, _t_eval_start, resumed_count, **snap)

    def _emit_record(rec: dict[str, Any]) -> None:
        if id_field not in rec:
            raise KeyError(f"Emitted record missing id_field={id_field!r}: {rec!r}")
        k = str(rec[id_field])
        rec_copy = dict(rec)
        if item_resume:
            if partial_sess is not None:
                partial_sess.append(rec_copy)
            else:
                append_partial_records(target_json_path, [rec_copy], config_sig=config_sig, fsync=True)
        snap: dict[str, Any] | None = None
        with _emit_lock:
            done_map[k] = rec_copy
            cur_done = len(done_map)
            _maybe_clear_auto_sub_locked(cur_done)
            now_m = time.monotonic()
            should_hb = total_count > 0 and (
                cur_done == total_count
                or cur_done == resumed_count + 1
                or (now_m - _last_hb_emit[0]) >= 5.0
            )
            if should_hb:
                _last_hb_emit[0] = now_m
                snap = _snapshot_sub_locked()
        if snap is not None:
            _emit_resumable_step_hb(phase, cur_done, total_count, _t_eval_start, resumed_count, **snap)

    # Expose batch emit, sub-progress & resumed snapshot helpers without altering 2-arg `run_fn` signature
    _emit_record.emit_batch = _emit_batch  # type: ignore[attr-defined]
    _emit_record.resumed_records = dict(done_map)  # type: ignore[attr-defined]
    _emit_record.set_sub_progress = _set_sub_progress  # type: ignore[attr-defined]
    _emit_record.inc_sub_progress = _inc_sub_progress  # type: ignore[attr-defined]

    hb: PartialHeartbeatThread | None = None
    if partial_heartbeat and item_resume and pending_items:
        hb = PartialHeartbeatThread(
            target_json_path,
            interval_s=heartbeat_interval_s,
            push_fn=heartbeat_push_fn,
            flush_sync_fn=(partial_sess.flush_sync if partial_sess is not None else None),
        )
        hb.start()

    global _ACTIVE_RESUMABLE_DEPTH
    with _RESUMABLE_STATE_LOCK:
        _ACTIVE_RESUMABLE_DEPTH += 1
        _ACTIVE_RESUMABLE_STACK.append(_resumable_ctx)
    _sink_entry = register_progress_sink(update_resumable_sub_progress, maybe_emit_resumable_keepalive)
    try:
        if pending_items:
            run_fn(pending_items, _emit_record)
    finally:
        unregister_progress_sink(_sink_entry)
        with _RESUMABLE_STATE_LOCK:
            _ACTIVE_RESUMABLE_DEPTH = max(0, _ACTIVE_RESUMABLE_DEPTH - 1)
            if _resumable_ctx in _ACTIVE_RESUMABLE_STACK:
                _ACTIVE_RESUMABLE_STACK.remove(_resumable_ctx)
        # Flush, fsync & close persistent partial handle BEFORE final heartbeat push & cleanup_partial()
        if partial_sess is not None:
            partial_sess.close()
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

    # Release fragmented residual VRAM before finalize_fn (prevents finalize telemetry/judge OOM!)
    if finalize_fn is not None:
        _try_clear_cuda()
        summary = finalize_fn(done_map)
        if isinstance(summary, dict):
            summary.setdefault("config_sig", config_sig)
            summary.setdefault("n_done", len(done_map))
    else:
        ordered_records = [done_map[k] for k, _ in keyed_items if k in done_map]
        summary = {
            "phase": phase,
            "config_sig": config_sig,
            "n_total": len(all_items),
            "n_done": len(ordered_records),
            "records": ordered_records,
        }

    is_incomplete = len(done_map) < len(all_items)
    if is_incomplete and not allow_partial_finalize:
        n_miss = len(all_items) - len(done_map)
        print(
            f"[WARN][INCOMPLETE_FINALIZE] phase={phase} finalized with {len(done_map)}/{len(all_items)} items "
            f"(missing={n_miss}); keeping partial checkpoint intact.",
            flush=True,
        )
        if isinstance(summary, dict):
            summary.setdefault("incomplete", True)
            summary.setdefault("n_missing", n_miss)

    atomic_write_json(str(target_json_path), summary)
    if item_resume and (not is_incomplete):
        cleanup_partial(target_json_path)
    return summary


def run_celeris_resumable_eval(
    items: Sequence[Any],
    target_json_path: str | os.PathLike[str],
    *,
    model: Any,
    tokenizer: Any | None = None,
    prompt_fn: Callable[[Any], Any],
    score_fn: Callable[..., dict[str, Any]],
    config_sig: str,
    id_field: str = "id",
    id_fn: Callable[[Any], str] | None = None,
    phase: str = "eval",
    initial_batch_size: int = 8,
    min_batch_size: int = 1,
    max_batch_size: int = 0,
    max_new_tokens: int = 256,
    decode_kwargs: dict[str, Any] | None = None,
    celeris_kwargs: dict[str, Any] | None = None,
    finalize_fn: Callable[[dict[str, dict[str, Any]]], dict[str, Any]] | None = None,
    nogo_monitor: Any | None = None,
    nogo_metric_key: str = "correct",
    nogo_metrics_fn: Callable[[dict[str, dict[str, Any]]], tuple[dict[str, Any], int | None]] | None = None,
    check_deadline: bool = True,
    engine: Any | None = None,
    batch_ctl: Any | None = None,
    skip_special_tokens: bool = True,
    **resumable_kwargs: Any,
) -> dict[str, Any]:
    """Canonical one-stop helper unifying `run_resumable_eval` + `EvalBatchClient` + `Celeris`.

    Eliminates multi-step manual boilerplate so eval scripts cannot forget `batch_ctl=`,
    `config_sig`, `PartialHeartbeatThread`, `ArmNoGoMonitor`, or `check_session_deadline`.

    `score_fn` may accept either `(item, output)` (where `output` is decoded `str` if `tokenizer`
    is provided, else the `FinishedSlot`) or `(item, text, slot)` (3 positional arguments).
    """
    from velarun.worker.batch_client import EvalBatchClient
    from velarun.worker.runtime import DEADLINE_EXIT_CODE, check_session_deadline

    all_items = list(items)
    total_n = len(all_items)

    # Determine whether score_fn accepts 3 args `(item, text, slot)` or 2 args `(item, output)`
    wants_three = False
    try:
        sig = inspect.signature(score_fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        wants_three = has_varargs or len(pos_params) >= 3
    except (TypeError, ValueError):
        wants_three = False

    nogo_records: dict[str, dict[str, Any]] = {}
    deadline_hit = {"stop": False}

    def _run_pending(pending_items: list[Any], emit_record: Callable[[dict[str, Any]], None]) -> None:
        resumed_map = getattr(emit_record, "resumed_records", None)
        if isinstance(resumed_map, dict) and resumed_map:
            nogo_records.update(resumed_map)
        ctl = batch_ctl
        if ctl is None:
            ctl = EvalBatchClient(
                initial_batch_size,
                min_batch_size=min_batch_size,
                max_batch_size=max_batch_size,
                tag=f"[{phase}]",
            )
        prompts = [prompt_fn(it) for it in pending_items]

        def _on_finish(slot: Any) -> None:
            idx = int(getattr(slot, "item_key", 0))
            item = pending_items[idx]
            gen_ids = getattr(slot, "gen_ids", None)
            if tokenizer is not None and gen_ids is not None:
                text = tokenizer.decode(gen_ids, skip_special_tokens=skip_special_tokens)
            else:
                text = str(getattr(slot, "text", ""))
            if wants_three:
                rec = dict(score_fn(item, text, slot))
            else:
                rec = dict(score_fn(item, text if tokenizer is not None else slot))
            if id_field not in rec:
                rec[id_field] = (
                    str(id_fn(item)) if id_fn is not None else _default_item_id(item, idx, id_field)
                )
            emit_record(rec)
            k_id = str(rec[id_field])
            nogo_records[k_id] = rec

            if nogo_monitor is not None:
                n_done_cur = len(nogo_records)
                if nogo_metrics_fn is not None:
                    metrics_d, k_hits = nogo_metrics_fn(nogo_records)
                else:
                    k_hits = sum(
                        1
                        for r in nogo_records.values()
                        if bool(r.get(nogo_metric_key, r.get("ok", r.get("passed", False))))
                    )
                    metrics_d = {nogo_metric_key: float(k_hits) / float(max(1, n_done_cur))}
                nogo_monitor.observe(done=n_done_cur, metrics=metrics_d, k=k_hits, total=total_n)

            if check_deadline and check_session_deadline(phase=phase, done=len(nogo_records), total=total_n):
                deadline_hit["stop"] = True
                sys.exit(DEADLINE_EXIT_CODE)

        gen_kw = dict(decode_kwargs or {})
        gen_kw.setdefault("max_new_tokens", int(max_new_tokens))
        gen_kw.setdefault("phase", phase)
        gen_kw["on_finish"] = _on_finish

        if engine is not None:
            engine.generate(prompts, **gen_kw)
        else:
            from celeris import Celeris  # type: ignore[import-not-found]

            ckw = dict(celeris_kwargs or {})
            if tokenizer is not None:
                ckw.setdefault("tokenizer", tokenizer)
            ckw["batch_ctl"] = ctl
            with Celeris(model, **ckw) as eng:
                eng.generate(prompts, **gen_kw)

    return run_resumable_eval(
        all_items,
        target_json_path,
        _run_pending,
        config_sig=config_sig,
        id_field=id_field,
        id_fn=id_fn,
        finalize_fn=finalize_fn,
        phase=phase,
        **resumable_kwargs,
    )


@dataclass
class StreamTaskSpec:
    """Declarative benchmark stream spec for zero-tail cross-benchmark slot-filling (`run_celeris_fused_stream`).

    Multiple `StreamTaskSpec`s sharing a resident model run in ONE continuous `Celeris.generate()`
    batching stream: when Task A enters its tail (`remaining < bs`), Task B's items immediately
    backfill the exact same Full CUDA Graph slots while each task maintains independent item-level
    `*.partial.jsonl` resume and finalizes its own `target_json_path` the instant its last item finishes.
    """

    name: str
    items: Sequence[Any]
    target_json_path: str | os.PathLike[str]
    prompt_fn: Callable[[Any], Any]
    score_fn: Callable[..., dict[str, Any]]
    config_sig: str
    id_field: str = "id"
    id_fn: Callable[[Any], str] | None = None
    max_new_tokens: int = 256
    prefill_group: str | None = None
    prefill_fn: Callable[[Any], Any] | None = None
    prefill_batch_fn: Callable[[list[Any]], list[Any]] | None = None
    prepare_fn: Callable[[Any], Any] | None = None
    finalize_fn: Callable[[dict[str, dict[str, Any]]], dict[str, Any]] | None = None
    skip_special_tokens: bool = True
    is_complete_fn: Callable[[dict[str, Any]], bool] | None = None
    extra_decode_kwargs: dict[str, Any] = field(default_factory=dict)


def _score_fn_wants_three(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        return has_varargs or len(pos_params) >= 3
    except (TypeError, ValueError):
        return False


def _estimate_prompt_len_fast(raw_prompt: Any) -> int:
    if isinstance(raw_prompt, dict):
        if raw_prompt.get("prompt_len") is not None:
            try:
                return int(raw_prompt["prompt_len"])
            except (TypeError, ValueError):
                pass
        for k in ("prompt_ids", "input_ids"):
            v = raw_prompt.get(k)
            if v is not None:
                return int(v.shape[-1]) if hasattr(v, "shape") else len(v)
        p = raw_prompt.get("prompt")
        if isinstance(p, str):
            return len(p) // 4
    if isinstance(raw_prompt, str):
        return len(raw_prompt) // 4
    if isinstance(raw_prompt, (list, tuple)):
        return len(raw_prompt)
    return 0


def run_celeris_fused_stream(
    tasks: Sequence[StreamTaskSpec],
    *,
    model: Any = None,
    tokenizer: Any | None = None,
    engine: Any | None = None,
    batch_ctl: Any | None = None,
    phase: str = "fused_stream",
    initial_batch_size: int = 8,
    min_batch_size: int = 1,
    max_batch_size: int = 0,
    decode_kwargs: dict[str, Any] | None = None,
    celeris_kwargs: dict[str, Any] | None = None,
    item_resume: bool = True,
    partial_heartbeat: bool = True,
    heartbeat_interval_s: float | None = None,
    heartbeat_push_fn: Callable[[Path], Any] | None = None,
    fsync_interval_s: float = 5.0,
    fsync_batch_n: int = 256,
    check_deadline: bool = True,
    clean_console: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run multiple same-model benchmarks in ONE continuous batching stream to eliminate tail waste.

    - Each `StreamTaskSpec` preserves independent `config_sig` item-level `*.partial.jsonl` resume.
    - Pending items are queued in `(task_idx, prompt_len)` order with per-item `max_new_tokens` and
      `prefill_group` so as soon as Task `i` enters its tail (`remaining < cur_bs`), Task `i+1`
      immediately backfills idle slots in the exact same CUDA Graph batch.
    - Each task finalizes its own `target_json_path` and cleans up its `.partial.jsonl` the exact
      moment its final item completes — while subsequent tasks keep the GPU at 100%.
    """
    from velarun.worker.batch_client import EvalBatchClient, verify_scheduler_handshake
    from velarun.worker.runtime import DEADLINE_EXIT_CODE, check_session_deadline

    if clean_console:
        term.install_clean_console()

    task_list = list(tasks)
    if not task_list:
        return {}

    summaries: dict[str, dict[str, Any]] = {}
    task_states: list[dict[str, Any]] = []
    fused_prompts: list[dict[str, Any]] = []
    item_meta: list[tuple[int, int, str, Any]] = []  # (state_idx, orig_idx, key_id, raw_item)

    for task in task_list:
        all_items = list(task.items)
        keyed: list[tuple[str, Any]] = [
            (str(task.id_fn(it)) if task.id_fn is not None else _default_item_id(it, i, task.id_field), it)
            for i, it in enumerate(all_items)
        ]
        valid_keys = {k for k, _ in keyed}
        done_map: dict[str, dict[str, Any]] = {}
        compact_complete: dict[str, Any] | None = None

        if item_resume:
            prev_done, compact_complete = _load_completed_json_state(
                task.target_json_path,
                config_sig=task.config_sig,
                n_expected=len(all_items),
                id_field=task.id_field,
                valid_keys=valid_keys,
                is_complete_fn=task.is_complete_fn,
            )
            if prev_done:
                done_map.update(prev_done)
            loaded = load_partial_records(
                task.target_json_path,
                config_sig=task.config_sig,
                id_field=task.id_field,
                valid_keys=valid_keys,
            )
            assert isinstance(loaded, dict)
            done_map.update(loaded)

        if compact_complete is not None and not done_map and len(all_items) > 0:
            term.ok("resume", f"fused[{task.name}] already complete via compact summary — skipping")
            summaries[task.name] = compact_complete
            continue

        pending_pairs = [(i, k, it) for i, (k, it) in enumerate(keyed) if k not in done_map]
        if not pending_pairs:
            if task.finalize_fn is not None:
                s_doc = task.finalize_fn(done_map)
                if isinstance(s_doc, dict):
                    s_doc.setdefault("config_sig", task.config_sig)
                    s_doc.setdefault("n_done", len(done_map))
            else:
                ordered = [done_map[k] for k, _ in keyed if k in done_map]
                s_doc = {
                    "phase": task.name,
                    "config_sig": task.config_sig,
                    "n_total": len(all_items),
                    "n_done": len(ordered),
                    "records": ordered,
                }
            atomic_write_json(str(task.target_json_path), s_doc)
            if item_resume:
                cleanup_partial(task.target_json_path)
            summaries[task.name] = s_doc
            continue

        st_idx = len(task_states)
        psess = (
            PartialAppendSession(
                task.target_json_path,
                config_sig=task.config_sig,
                fsync=True,
                fsync_interval_s=fsync_interval_s,
                fsync_batch_n=fsync_batch_n,
            )
            if item_resume
            else None
        )
        hb_thr: PartialHeartbeatThread | None = None
        if partial_heartbeat and item_resume:
            hb_thr = PartialHeartbeatThread(
                task.target_json_path,
                interval_s=heartbeat_interval_s,
                push_fn=heartbeat_push_fn,
                flush_sync_fn=(psess.flush_sync if psess is not None else None),
            )
            hb_thr.start()

        task_states.append({
            "task": task,
            "all_items": all_items,
            "keyed": keyed,
            "done_map": done_map,
            "partial_sess": psess,
            "hb": hb_thr,
            "wants_three": _score_fn_wants_three(task.score_fn),
            "finalized": False,
        })

        for orig_i, k_id, raw_it in pending_pairs:
            p_raw = task.prompt_fn(raw_it)
            if isinstance(p_raw, dict):
                p_dict = dict(p_raw)
            elif isinstance(p_raw, str):
                p_dict = {"prompt": p_raw}
            else:
                p_dict = {"prompt_ids": list(p_raw)}
            p_dict["_vr_stream_task"] = st_idx
            p_dict["_vr_stream_idx"] = len(fused_prompts)
            p_dict.setdefault("max_new_tokens", int(task.max_new_tokens))
            p_dict.setdefault("prefill_group", task.prefill_group or task.name)
            p_dict["_vr_len_est"] = _estimate_prompt_len_fast(p_dict)
            fused_prompts.append(p_dict)
            item_meta.append((st_idx, orig_i, k_id, raw_it))

    if not fused_prompts:
        return summaries

    if len(fused_prompts) > 1:
        verify_scheduler_handshake(require_eval_ctrl=False, context=f"run_celeris_fused_stream({phase})")

    total_fused = len(fused_prompts)
    finished_fused = [0]
    t0_fused = time.monotonic()
    last_hb_ts = [0.0]
    lock = threading.Lock()
    _emit_resumable_step_hb(phase, 0, total_fused, t0_fused, 0)

    def _finalize_task_state(st: dict[str, Any], *, partial_ok: bool = False) -> None:
        if st["finalized"]:
            return
        st["finalized"] = True
        task: StreamTaskSpec = st["task"]
        if st["partial_sess"] is not None:
            st["partial_sess"].close()
            st["partial_sess"] = None
        if st["hb"] is not None:
            st["hb"].stop(final_flush=True)
            st["hb"] = None
        done_map = st["done_map"]
        all_items = st["all_items"]
        if task.finalize_fn is not None:
            summary = task.finalize_fn(done_map)
            if isinstance(summary, dict):
                summary.setdefault("config_sig", task.config_sig)
                summary.setdefault("n_done", len(done_map))
        else:
            ordered = [done_map[k] for k, _ in st["keyed"] if k in done_map]
            summary = {
                "phase": task.name,
                "config_sig": task.config_sig,
                "n_total": len(all_items),
                "n_done": len(ordered),
                "records": ordered,
            }
        is_inc = len(done_map) < len(all_items)
        if is_inc and not partial_ok and isinstance(summary, dict):
            summary.setdefault("incomplete", True)
            summary.setdefault("n_missing", len(all_items) - len(done_map))
        atomic_write_json(str(task.target_json_path), summary)
        if item_resume and not is_inc:
            cleanup_partial(task.target_json_path)
        summaries[task.name] = summary

    any_custom_pf = any(
        (st["task"].prefill_fn is not None or st["task"].prefill_batch_fn is not None)
        for st in task_states
    )
    any_prepare = any(st["task"].prepare_fn is not None for st in task_states)

    def _make_dispatch_prefill_batch(eng_ref: Any) -> Callable[[list[Any]], list[Any]] | None:
        if not any_custom_pf:
            return None

        def _dispatch_batch(batch_entries: list[Any]) -> list[Any]:
            out: list[Any] = [None] * len(batch_entries)
            by_task: dict[int, list[tuple[int, Any]]] = {}
            for pos, e in enumerate(batch_entries):
                t_i = int(e.get("_vr_stream_task", 0)) if isinstance(e, dict) else 0
                by_task.setdefault(t_i, []).append((pos, e))
            for t_i, pairs in by_task.items():
                tk: StreamTaskSpec = task_states[t_i]["task"]
                sub_e = [e for _, e in pairs]
                if tk.prefill_batch_fn is not None:
                    slots = tk.prefill_batch_fn(sub_e)
                elif tk.prefill_fn is not None:
                    slots = [tk.prefill_fn(e) for e in sub_e]
                elif hasattr(eng_ref, "prefill_batch"):
                    slots = eng_ref.prefill_batch(sub_e)
                else:
                    raise RuntimeError(
                        f"StreamTaskSpec {tk.name!r} has no prefill_fn while sibling task uses custom prefill "
                        "and engine lacks `.prefill_batch(...)`"
                    )
                for (pos, _), sl in zip(pairs, slots):
                    out[pos] = sl
            return out

        return _dispatch_batch

    def _dispatch_prepare(entry: Any) -> Any:
        if isinstance(entry, dict) and "_vr_stream_task" in entry:
            t_i = int(entry["_vr_stream_task"])
            pfn = task_states[t_i]["task"].prepare_fn
            if pfn is not None:
                res = pfn(entry)
                if isinstance(res, dict):
                    res.setdefault("_vr_stream_task", t_i)
                    res.setdefault("_vr_stream_idx", entry.get("_vr_stream_idx"))
                return res
        return entry

    def _on_finish(slot: Any) -> None:
        idx = int(getattr(slot, "item_key", 0))
        st_idx, _orig_i, k_id, raw_item = item_meta[idx]
        st = task_states[st_idx]
        tk: StreamTaskSpec = st["task"]
        gen_ids = getattr(slot, "gen_ids", None)
        if tokenizer is not None and gen_ids is not None:
            text = tokenizer.decode(gen_ids, skip_special_tokens=tk.skip_special_tokens)
        else:
            text = str(getattr(slot, "text", ""))
        if st["wants_three"]:
            rec = dict(tk.score_fn(raw_item, text, slot))
        else:
            out_val = text if (tokenizer is not None or hasattr(slot, "text")) else slot
            rec = dict(tk.score_fn(raw_item, out_val))
        rec.setdefault(tk.id_field, k_id)
        if st["partial_sess"] is not None:
            st["partial_sess"].append(rec)
        with lock:
            st["done_map"][str(rec[tk.id_field])] = rec
            finished_fused[0] += 1
            cur_f = finished_fused[0]
            task_done_now = len(st["done_map"]) >= len(st["all_items"])
            now_m = time.monotonic()
            if cur_f == total_fused or cur_f == 1 or (now_m - last_hb_ts[0]) >= 5.0:
                last_hb_ts[0] = now_m
                _emit_resumable_step_hb(phase, cur_f, total_fused, t0_fused, 0)
        if task_done_now:
            _finalize_task_state(st)
        if check_deadline and check_session_deadline(phase=phase, done=finished_fused[0], total=total_fused):
            sys.exit(DEADLINE_EXIT_CODE)

    ctl = batch_ctl
    if ctl is None and engine is None:
        ctl = EvalBatchClient(
            initial_batch_size,
            min_batch_size=min_batch_size,
            max_batch_size=max_batch_size,
            tag=f"[{phase}]",
        )

    gen_kw = dict(decode_kwargs or {})
    max_nt_global = max(int(st["task"].max_new_tokens) for st in task_states)
    gen_kw.setdefault("max_new_tokens", max_nt_global)
    gen_kw.setdefault("phase", phase)
    gen_kw["on_finish"] = _on_finish
    gen_kw.setdefault(
        "queue_sort_key",
        lambda entry: (
            int(entry.get("_vr_stream_task", 0)) if isinstance(entry, dict) else 0,
            int(entry.get("_vr_len_est", 0)) if isinstance(entry, dict) else 0,
        ),
    )
    if any_prepare and "prepare_fn" not in gen_kw:
        gen_kw["prepare_fn"] = _dispatch_prepare

    try:
        if engine is not None:
            pf_disp = _make_dispatch_prefill_batch(engine)
            if pf_disp is not None:
                gen_kw["prefill_batch_fn"] = pf_disp
            engine.generate(fused_prompts, **gen_kw)
        else:
            from celeris import Celeris  # type: ignore[import-not-found]

            ckw = dict(celeris_kwargs or {})
            if tokenizer is not None:
                ckw.setdefault("tokenizer", tokenizer)
            if ctl is not None:
                ckw["batch_ctl"] = ctl
            with Celeris(model, **ckw) as eng:
                pf_disp = _make_dispatch_prefill_batch(eng)
                if pf_disp is not None:
                    gen_kw["prefill_batch_fn"] = pf_disp
                eng.generate(fused_prompts, **gen_kw)
    finally:
        for st in task_states:
            _finalize_task_state(st)

    return summaries
