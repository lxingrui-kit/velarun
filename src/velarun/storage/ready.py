#!/usr/bin/env python3
"""Two-phase artifact readiness registry.

Producers commit a marker only after writing all required payload files;
consumers query `ReadyRegistry` (backed by atomic per-artifact JSON records)
instead of guessing from directory existence during background restore.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import glob
import json
import os
import re
import sys
import time
from typing import Callable


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slug(rel: str) -> str:
    return rel.strip("/").replace("/", "__").replace("\\", "__") + ".json"


@dataclass(frozen=True)
class ArtifactSpec:
    """Defines what files make an artifact directory complete & ready."""

    marker: str = "arch.txt"
    required: tuple[str, ...] = ("adapter_model.safetensors",)
    meta_file: str = "ckpt_meta.json"
    epochs_key: str = "epochs_done"
    scan_subdirs: tuple[str, ...] = ("adapters", "artifacts")
    legacy_regex: str | None = None

    def compile_legacy(self) -> re.Pattern[str] | None:
        return re.compile(self.legacy_regex) if self.legacy_regex else None


class ReadyRegistry:
    """File-backed atomic readiness registry for a workspace."""

    def __init__(
        self,
        workdir: str | None = None,
        state_dir: str | None = None,
        spec: ArtifactSpec | None = None,
        name_mapper: Callable[[str], str | None] | None = None,
    ) -> None:
        self.root = os.path.abspath(
            workdir or os.environ.get("VR_WORKDIR_REPO") or os.getcwd()
        )
        self.state_dir = os.path.abspath(
            state_dir
            or os.environ.get("VR_STATE_DIR")
            or os.path.join(self.root, "logs", "runner")
        )
        self.ready_dir = os.path.join(self.state_dir, "ready")
        self.scan_sentinel = os.path.join(self.state_dir, ".ready_scan.json")
        self.restore_pid_file = os.path.join(self.state_dir, ".restore.pid")
        self.spec = spec or ArtifactSpec()
        self._name_mapper = name_mapper
        self._legacy_pat = self.spec.compile_legacy()

    def rel(self, path: str) -> str:
        ap = os.path.abspath(path)
        try:
            return os.path.relpath(ap, self.root).replace("\\", "/")
        except ValueError:
            return ap.replace("\\", "/")

    def abs(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.root, path)

    def missing(self, path: str, *, require_marker: bool = True) -> str:
        """Return first missing/empty required filename, or '' if complete."""
        d = self.abs(path)
        checks = (
            ((self.spec.marker,) if require_marker else ())
            + tuple(self.spec.required)
        )
        for name in checks:
            if not name:
                continue
            try:
                if os.path.getsize(os.path.join(d, name)) > 0:
                    continue
            except OSError:
                pass
            return name
        return ""

    def begin_write(self, path: str) -> None:
        """Clear marker & ready record before overwriting an artifact directory."""
        d = self.abs(path)
        marker_path = os.path.join(d, self.spec.marker)
        try:
            if os.path.exists(marker_path):
                os.remove(marker_path)
        except OSError:
            pass
        rec_path = os.path.join(self.ready_dir, _slug(self.rel(d)))
        try:
            if os.path.exists(rec_path):
                os.remove(rec_path)
        except OSError:
            pass

    def commit(
        self,
        path: str,
        *,
        marker_text: str = "ready\n",
        kind: str | None = None,
        tag: str | None = None,
        ep: int | None = None,
        extra: dict | None = None,
    ) -> str | None:
        """Phase-2 commit: verify payload files exist, write marker atomically, publish record."""
        d = self.abs(path)
        os.makedirs(d, exist_ok=True)
        lack_payload = self.missing(d, require_marker=False)
        if lack_payload:
            print(
                f"[ready] 拒绝提交（缺 {lack_payload}）：{self.rel(d)}",
                file=sys.stderr,
                flush=True,
            )
            return None
        marker_path = os.path.join(d, self.spec.marker)
        if not os.path.exists(marker_path) or os.path.getsize(marker_path) == 0:
            tmp = os.path.join(d, f".{self.spec.marker}.tmp{os.getpid()}")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(marker_text or "ready\n")
            os.replace(tmp, marker_path)
        return self.publish(d, kind=kind, tag=tag, ep=ep, extra=extra)

    def publish(
        self,
        path: str,
        *,
        kind: str | None = None,
        tag: str | None = None,
        ep: int | None = None,
        extra: dict | None = None,
    ) -> str | None:
        """Register directory as ready if marker & required files are non-empty."""
        d = self.abs(path)
        rel = self.rel(d)
        lack = self.missing(d)
        if lack:
            print(f"[ready] 不登记（缺 {lack}）：{rel}", file=sys.stderr, flush=True)
            return None
        rec: dict = {"path": rel, "ts": _now()}
        if kind:
            rec["kind"] = kind
        if tag:
            rec["tag"] = tag
        if ep is not None:
            rec["ep"] = int(ep)
        if extra:
            rec.update(extra)
        try:
            os.makedirs(self.ready_dir, exist_ok=True)
            tmp = os.path.join(self.ready_dir, f".tmp{os.getpid()}")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False)
            os.replace(tmp, os.path.join(self.ready_dir, _slug(rel)))
        except OSError as exc:
            print(f"[ready] 登记失败（不影响运行）{rel}: {exc}", file=sys.stderr)
        return rel

    def record(self, path: str) -> dict | None:
        d = self.abs(path)
        fp = os.path.join(self.ready_dir, _slug(self.rel(d)))
        try:
            with open(fp, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

    def is_ready(self, path: str) -> bool:
        return self.record(path) is not None

    def epochs_of(self, path: str) -> int | None:
        d = self.abs(path)
        try:
            with open(os.path.join(d, self.spec.meta_file), encoding="utf-8") as f:
                return int(json.load(f)[self.spec.epochs_key])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def epochs_done(self, arm_dir: str) -> int | None:
        d = self.abs(arm_dir)
        seen = [self.epochs_of(d), self.epochs_of(os.path.join(d, "best"))]
        ep_root = os.path.join(d, "epochs")
        try:
            for name in os.listdir(ep_root):
                seen.append(self.epochs_of(os.path.join(ep_root, name)))
        except OSError:
            pass
        got = [x for x in seen if x is not None]
        return max(got) if got else None

    def short_epochs(self, arm_dir: str, epochs: int) -> str:
        done = self.epochs_done(arm_dir)
        if done is None:
            return f"{self.spec.meta_file} 缺 {self.spec.epochs_key}（轮数未知）"
        if done < int(epochs):
            return f"{self.spec.epochs_key}={done} < {int(epochs)}"
        return ""

    def complete(self, path: str, min_epochs: int | None = None) -> bool:
        """Return True iff path has a ready record, passes missing(), and meets min_epochs."""
        if not self.is_ready(path):
            return False
        if self.missing(path):
            return False
        if min_epochs is not None and self.short_epochs(path, min_epochs):
            return False
        return True

    def adopt_name(self, name: str) -> str | None:
        if self._name_mapper is not None:
            return self._name_mapper(name)
        if self._legacy_pat is not None:
            m = self._legacy_pat.match(name)
            if m and m.lastindex and m.lastindex >= 2:
                return f"{m.group(1)}_{m.group(2)}"
        return None

    def adopt_rel(self, rel: str) -> str:
        head, _, base = rel.replace("\\", "/").rpartition("/")
        new = self.adopt_name(base)
        if not new:
            return rel
        return f"{head}/{new}" if head else new

    def adopt_dirs(self, base: str | None = None) -> list[str]:
        if self._name_mapper is None and self._legacy_pat is None:
            return []
        base = base or os.path.join(self.root, self.spec.scan_subdirs[0])
        moved: list[str] = []
        try:
            names = sorted(os.listdir(base))
        except OSError:
            return moved
        for name in names:
            if name.startswith("."):
                continue
            new = self.adopt_name(name)
            if not new:
                continue
            src, dst = os.path.join(base, name), os.path.join(base, new)
            if os.path.exists(dst):
                continue
            try:
                os.rename(src, dst)
            except OSError as exc:
                print(
                    f"[ready] 改名失败（不影响调度）{self.rel(src)}: {exc}",
                    file=sys.stderr,
                )
                continue
            moved.append(self.rel(dst))
        return moved

    def scan(self) -> int:
        """Walk configured subdirs, register complete marker directories, write sentinel."""
        n = 0
        bad: list[str] = []
        seen_bases: set[str] = set()
        for sub in self.spec.scan_subdirs:
            base = self.abs(sub)
            if base in seen_bases or not os.path.isdir(base):
                continue
            seen_bases.add(base)
            self.adopt_dirs(base)
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                if self.spec.marker in filenames:
                    if self.publish(dirpath):
                        n += 1
                    else:
                        bad.append(self.rel(dirpath))
        try:
            os.makedirs(os.path.dirname(self.scan_sentinel), exist_ok=True)
            tmp = self.scan_sentinel + f".tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(
                    {"ts": _now(), "n": n, "bad": bad, "pid": os.getpid()},
                    f,
                    ensure_ascii=False,
                )
            os.replace(tmp, self.scan_sentinel)
        except OSError as exc:
            print(f"[ready] 写扫描哨兵失败: {exc}", file=sys.stderr)
        print(
            f"[ready] 已登记 {n} 个完整目录 → {self.rel(self.ready_dir)}",
            flush=True,
        )
        if bad:
            print(
                f"[ready] !!! {len(bad)} 个目录有 {self.spec.marker} 但缺必需文件：",
                file=sys.stderr,
            )
            for rel in bad:
                print(f"[ready]     不完整: {rel}", file=sys.stderr, flush=True)
        return n

    def scan_done(self) -> bool:
        return os.path.exists(self.scan_sentinel)

    def ensure(self) -> None:
        if not self.scan_done():
            self.scan()

    @staticmethod
    def _alive(pid: int) -> bool:
        if os.name != "posix":
            return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    @staticmethod
    def _is_restore(pid: int) -> bool:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
            return b"sync" in raw or b"vr-sync" in raw
        except OSError:
            return False

    def wait_scan(self, max_min: float | None = None) -> bool:
        if self.scan_done():
            return True
        pid = None
        try:
            with open(self.restore_pid_file, encoding="utf-8") as f:
                pid = int(f.read().strip())
        except (OSError, ValueError):
            pass
        if pid is None or not self._alive(pid) or not self._is_restore(pid):
            self.ensure()
            return self.scan_done()
        cap = float(max_min or os.environ.get("VR_RESTORE_WAIT_MIN") or "20") * 60.0
        t0 = time.time()
        while time.time() - t0 < cap:
            if self.scan_done():
                return True
            if not self._alive(pid):
                self.ensure()
                return self.scan_done()
            time.sleep(2.0)
        self.ensure()
        return self.scan_done()

    def point_ready(self, tag: str, ep: int, subdir: str = "adapters") -> bool:
        self.ensure()
        d = os.path.join(self.root, subdir, f"{tag}_ckpt_ep{ep}")
        return self.record(d) is not None and not self.missing(d)

    def eps(self, tag: str, n: int, subdir: str = "adapters") -> list[int]:
        return [ep for ep in range(1, n + 1) if self.point_ready(tag, ep, subdir=subdir)]

    def wait_list(self, arm_dir: str) -> list[str]:
        """Return canonical list of files that downstream jobs should pass to `wait=`."""
        rel = self.rel(arm_dir).rstrip("/")
        files = [self.spec.marker, *self.spec.required]
        if self.spec.meta_file and self.spec.meta_file not in files:
            files.append(self.spec.meta_file)
        return [f"{rel}/{fn}" for fn in files]

    def list_records(self) -> list[dict]:
        out: list[dict] = []
        for fp in sorted(glob.glob(os.path.join(self.ready_dir, "*.json"))):
            try:
                with open(fp, encoding="utf-8") as f:
                    rec = json.load(f)
                if isinstance(rec, dict):
                    out.append(rec)
            except (OSError, json.JSONDecodeError):
                continue
        return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Manage artifact readiness records.")
    ap.add_argument("cmd", choices=["scan", "list", "publish", "wait"])
    ap.add_argument("path", nargs="?", default=None)
    ap.add_argument("--workdir", default=os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
    ap.add_argument("--state-dir", default=os.environ.get("VR_STATE_DIR") or None)
    ap.add_argument("--marker", default="arch.txt")
    ap.add_argument("--required", default="adapter_model.safetensors")
    ap.add_argument("--scan-dirs", default="adapters,artifacts")
    args = ap.parse_args(argv)

    req = tuple(x.strip() for x in args.required.split(",") if x.strip())
    sdirs = tuple(x.strip() for x in args.scan_dirs.split(",") if x.strip())
    reg = ReadyRegistry(
        workdir=args.workdir,
        state_dir=args.state_dir,
        spec=ArtifactSpec(marker=args.marker, required=req, scan_subdirs=sdirs),
    )
    if args.cmd == "scan":
        reg.scan()
        return 0
    if args.cmd == "wait":
        ok = reg.wait_scan()
        print(f"[ready] 本地登记 {'就绪' if ok else '未就绪'}（{reg.rel(reg.scan_sentinel)}）")
        return 0 if ok else 1
    if args.cmd == "publish":
        if not args.path:
            ap.error("publish requires a directory path")
        print(reg.publish(args.path))
        return 0
    for rec in reg.list_records():
        print(f"{rec.get('ts', '')}  {rec.get('path', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
