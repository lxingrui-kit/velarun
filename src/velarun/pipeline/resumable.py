"""Signature-validated per-item resumable JSONL logger & atomic summary writer."""
from __future__ import annotations

import json
import os
from typing import Any, Iterable

from velarun.pipeline.checkpoint import PartialAppendSession


class ResumableLog:
    """Crash-safe per-item JSONL progress log with automatic signature invalidation.

    Designed for long-running resumable evaluation pipelines:
    - Each row appended to `jsonl_path` carries `signature` under `sig_field`.
    - Uses `PartialAppendSession` for a persistent open handle + coalesced `os.fsync()`.
    - If `signature` changes (new checkpoint, modified prompt/hyperparams), stale
      JSONL/summary artifacts are discarded instead of mixing incompatible records.
    - If `jsonl_path` is missing but `summary_path` contains `"records"` matching
      the same `signature`, previously completed records are recovered automatically.
    """

    def __init__(
        self,
        jsonl_path: str,
        summary_path: str | None = None,
        *,
        signature: str,
        id_field: str = "qid",
        sig_field: str = "ckpt",
        fsync_interval_s: float = 5.0,
        fsync_batch_n: int = 32,
    ) -> None:
        self.jsonl_path = os.path.abspath(jsonl_path)
        self.summary_path = os.path.abspath(summary_path) if summary_path else None
        self.signature = str(signature)
        self.id_field = id_field
        self.sig_field = sig_field
        self._fsync_interval_s = float(fsync_interval_s)
        self._fsync_batch_n = int(fsync_batch_n)
        self._fh = None
        self._session: PartialAppendSession | None = None

    def _get_session(self, *, fsync: bool = True) -> PartialAppendSession:
        if self._session is None or self._session._closed:
            self._session = PartialAppendSession(
                self.jsonl_path,
                config_sig=self.signature,
                sig_field=self.sig_field,
                write_header=False,
                fsync=fsync,
                fsync_interval_s=self._fsync_interval_s,
                fsync_batch_n=self._fsync_batch_n,
                exact_path=True,
            )
        return self._session

    def flush_sync(self) -> None:
        """Flush and fsync any buffered JSONL records."""
        if self._session is not None:
            self._session.flush_sync()

    def close(self) -> None:
        """Flush, fsync, and release the underlying JSONL file handle."""
        sess = self._session
        self._session = None
        if sess is not None:
            sess.close()

    def __enter__(self) -> "ResumableLog":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _read_jsonl(self) -> dict[str, dict[str, Any]]:
        self.flush_sync()
        done: dict[str, dict[str, Any]] = {}
        try:
            with open(self.jsonl_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(rec, dict) and self.id_field in rec:
                        done[str(rec[self.id_field])] = rec
        except OSError:
            pass
        return done

    def _remove_stale(self) -> None:
        self.close()
        for p in (self.jsonl_path, self.summary_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    def load_done(self, *, no_resume: bool = False) -> dict[str, dict[str, Any]]:
        """Load valid completed items keyed by `id_field`, discarding stale mismatched logs."""
        if no_resume:
            self._remove_stale()
            return {}

        done = self._read_jsonl()
        if not done and self.summary_path and os.path.exists(self.summary_path):
            try:
                with open(self.summary_path, encoding="utf-8") as f:
                    prev = json.load(f)
            except (OSError, ValueError):
                prev = {}
            prev_sig = prev.get("sig")
            if prev_sig == self.signature:
                for rec in prev.get("records") or []:
                    if isinstance(rec, dict) and self.id_field in rec and rec.get(self.sig_field) == self.signature:
                        done[str(rec[self.id_field])] = rec
            elif prev_sig is not None:
                print(
                    f"[resume] 丢弃旧汇总（签名 {prev_sig} != {self.signature}）→ 重新开始",
                    flush=True,
                )
                self._remove_stale()
                return {}

        other = [k for k, rec in done.items() if rec.get(self.sig_field) != self.signature]
        if other:
            print(
                f"[resume] 丢弃 {len(other)} 条旧记录（签名不是 {self.signature}）→ 重新开始",
                flush=True,
            )
            self._remove_stale()
            return {}
        return done

    def pending(self, rows: list[dict[str, Any]], *, no_resume: bool = False) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
        """Return `(done_map, pending_rows)` for `rows` keyed by `id_field`."""
        done = self.load_done(no_resume=no_resume)
        todo = [r for r in rows if str(r[self.id_field]) not in done]
        return done, todo

    def is_complete(self, total_rows: int) -> bool:
        """Return True iff summary file matches `total_rows` and current `signature`."""
        if not self.summary_path or not os.path.exists(self.summary_path):
            return False
        try:
            with open(self.summary_path, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            return False
        return old.get("n") == int(total_rows) and old.get("sig") == self.signature

    def append(self, record: dict[str, Any], *, flush: bool = True) -> dict[str, Any]:
        """Append a completed record to `jsonl_path`, stamping `sig_field`."""
        rec = dict(record)
        rec[self.sig_field] = self.signature
        sess = self._get_session(fsync=bool(flush))
        sess.append(rec)
        return rec

    def append_batch(self, records: Iterable[dict[str, Any]], *, flush: bool = True) -> list[dict[str, Any]]:
        """Append a batch of completed records to `jsonl_path` under a single lock/flush."""
        out: list[dict[str, Any]] = []
        for record in records:
            rec = dict(record)
            rec[self.sig_field] = self.signature
            out.append(rec)
        if out:
            sess = self._get_session(fsync=bool(flush))
            sess.append_batch(out)
        return out

    def save_summary(
        self,
        summary: dict[str, Any],
        *,
        include_records: bool = False,
    ) -> str:
        """Atomically write summary JSON (requiring `self.summary_path`) and close JSONL handle."""
        if not self.summary_path:
            raise ValueError("summary_path was not set on ResumableLog")
        self.close()
        os.makedirs(os.path.dirname(self.summary_path) or ".", exist_ok=True)
        payload = dict(summary)
        payload.setdefault("sig", self.signature)
        if include_records and "records" not in payload:
            payload["records"] = list(self.load_done().values())
        tmp = f"{self.summary_path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.summary_path)
        return self.summary_path
