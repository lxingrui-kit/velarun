#!/usr/bin/env python3
"""Dual-track artifact sync:
  - Small files (metrics JSON, logs, reports, perf profiles) -> Git repository (`velarun.storage.git_sync`)
  - Large files (weights, checkpoints, > threshold) -> Local/Drive directory store (`velarun.storage.dir_store`)

Supports two-phase `restore` (metadata <= `--max-size-kb` first, payload in background),
multi-pod concurrent git push rebase/reset retry, and `vr-sync` CLI.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fnmatch
import glob
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import threading
from typing import Callable

from velarun._primitives import atomic_write_json
from velarun.storage.dir_store import (
    DEFAULT_LARGE_EXTS,
    DirStoreClient,
    _manifest_lock,
    plan_purge,
)
from velarun.storage.git_sync import GitSyncHelper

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
            self.workdir = os.path.abspath(os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
        else:
            self.workdir = os.path.abspath(self.workdir)
        if not self.state_dir:
            self.state_dir = os.path.abspath(
                os.environ.get("VR_STATE_DIR") or os.path.join(self.workdir, "logs", "runner")
            )
        if not self.namespace:
            self.namespace = (os.environ.get("VR_NAMESPACE") or "default").strip().strip("/")
        if not self.shared_prefix:
            self.shared_prefix = (
                os.environ.get("VR_SHARED_PREFIX") or f"{self.namespace.split('/')[0]}/shared"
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
    def store_prefix(self) -> str:
        return self.namespace.strip("/")

    @property
    def b2_prefix(self) -> str:
        return self.store_prefix

    def set_namespace(self, ns: str | None) -> str:
        clean = (ns or "").strip().strip("/")
        if clean:
            self.namespace = clean
        return self.store_prefix


class DualTrackSync:
    """Parameterized dual-track sync (Git for small files, `DirStoreClient` for large files)."""

    def __init__(self, config: SyncConfig | None = None, *, client=None) -> None:
        self.cfg = config or SyncConfig()
        self._injected_client = client
        self._local_env_cache: dict[str, str] | None = None
        self._git_helper = GitSyncHelper(self)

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

    def store_configured(self, write: bool = False) -> bool:
        _ = write
        return self._injected_client is not None or bool(self.store_dir())

    def store_bucket(self) -> str:
        return self.cfg.default_bucket

    def run_id(self) -> str:
        return (
            os.environ.get("VR_RUN_ID", "").strip()
            or "run-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        )

    def store_key(self, rel: str, rid: str | None) -> str:
        if rid == "shared":
            return f"{self.cfg.shared_prefix}/{rel}"
        return (
            f"{self.cfg.store_prefix}/runs/{rid}/{rel}"
            if rid
            else f"{self.cfg.store_prefix}/latest/{rel}"
        )

    def b2_key(self, rel: str, rid: str | None) -> str:
        return self.store_key(rel, rid)

    def manifest_key(self) -> str:
        return f"{self.cfg.store_prefix}/latest.json"

    def client(self):
        if self._injected_client is not None:
            return self._injected_client
        sdir = self.store_dir()
        if not sdir:
            raise RuntimeError("VR_STORE_DIR is not configured and no store client was injected.")
        return DirStoreClient(sdir)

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

    # --- Delegated Git operations ---
    def clear_stale_git_locks(self, *, max_age_s: float = 60.0, extra_stderr: str = "") -> list[str]:
        return self._git_helper.clear_stale_git_locks(max_age_s=max_age_s, extra_stderr=extra_stderr)

    def _clean_orphan_index_lock(self, max_age_s: float = 60.0) -> bool:
        return bool(self.clear_stale_git_locks(max_age_s=max_age_s))

    def git(self, *args: str, check: bool = True, timeout: int = 300):
        return self._git_helper.git(*args, check=check, timeout=timeout)

    def ensure_git_identity(self) -> None:
        self._git_helper.ensure_git_identity()

    def ensure_git_remote(self) -> None:
        self._git_helper.ensure_git_remote()

    def git_fallback(self, files: list[str], rid: str) -> str:
        return self._git_helper.git_fallback(files, rid)

    def git_preflight(self) -> int:
        return self._git_helper.git_preflight()

    def git_push(self, files: list[str], rid: str, stage: str | None = None, tag: str = "") -> bool:
        return self._git_helper.git_push(files, rid, stage=stage, tag=tag)

    # --- Artifact discovery & classification ---
    def walk_artifacts(self, *, only_run_id: str | None = None) -> list[str]:
        out: list[str] = []
        rid_filter = str(only_run_id or "").strip()
        if rid_filter:
            log_rel = (
                os.path.relpath(self.cfg.state_dir, self.root).replace("\\", "/")
                if os.path.isabs(self.cfg.state_dir)
                else self.cfg.state_dir
            )
            for d in (f"results/{rid_filter}", f"{log_rel}/{rid_filter}"):
                base = os.path.join(self.root, d)
                if not os.path.isdir(base):
                    continue
                for dirpath, dirnames, filenames in os.walk(base):
                    dirnames[:] = [x for x in dirnames if x not in (".git", "__pycache__", ".upq", ".utq")]
                    for fn in filenames:
                        rel = os.path.relpath(os.path.join(dirpath, fn), self.root).replace("\\", "/")
                        if not self._is_excluded(rel):
                            out.append(rel)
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

    # --- Manifest & Upload ---
    def _read_manifest_raw(self, client, bucket: str) -> dict | None:
        try:
            body = client.get_object(Bucket=bucket, Key=self.manifest_key())["Body"].read()
            files = json.loads(body).get("files") or {}
            return {k: v for k, v in files.items() if isinstance(v, dict)}
        except Exception:
            return None

    def read_manifest(self, client, bucket: str) -> dict | None:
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
        if not self.cfg.cross_run_dedup or not isinstance(prev_entry, dict):
            return None
        if prev_entry.get("size") != size or not prev_entry.get("run"):
            return None
        prev_sha = prev_entry.get("sha256")
        if prev_sha and prev_sha != sha256:
            return None
        prev_key = self.store_key(rel, prev_entry.get("run"))
        if prev_sha == sha256:
            try:
                head = wclient.head_object(Bucket=bucket, Key=prev_key)
                if int(head.get("ContentLength") or -1) == size:
                    return dict(prev_entry)
            except Exception:
                return None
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
        run_base = f"{self.cfg.store_prefix}/runs/{rid}/"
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

    # --- Commands ---
    @staticmethod
    def _write_marker(path: str, payload: dict) -> None:
        atomic_write_json(path, payload)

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

    def _backfill_drive_results(
        self,
        client,
        entries: dict[str, tuple[str | None, int | None]],
        *,
        current_run_id: str | None = None,
    ) -> int:
        root = getattr(client, "root", None)
        if not root:
            return 0
        runs_dir = os.path.join(root, *self.cfg.store_prefix.split("/"), "runs")
        if not os.path.isdir(runs_dir):
            return 0
        tracked = self._git_helper.git_tracked_set("results")
        tracked_dirs = self._git_helper.git_tracked_result_dirs() if self.cfg.anti_resurrection else set()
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
            f"Drive:{sdir}/{self.cfg.store_prefix}/runs/{rid}/"
            if sdir
            else "(no store configured)"
        )
        print(f"run_id = {rid}   store = {dest_desc}")
        n_git = n_store = 0
        for rel in self.walk_artifacts():
            dest, why = self.classify(rel)
            n_git += dest == "git"
            n_store += dest != "git"
            print(f"  [{dest:>3}] {rel}  ({why})")
        print(f"共 {n_git + n_store} 个文件: git {n_git} / store {n_store}")
        return 0

    def cmd_push(
        self,
        *,
        run_id: str | None = None,
        stage: str | None = None,
        tag: str | None = None,
        git_only: bool = False,
        store_only: bool = False,
        b2_only: bool = False,
        force: bool = False,
        jobs: int | None = None,
        only_run_id: str | None = None,
        include_partial: bool = False,
        partial_run_prefix: str | None = None,
    ) -> int:
        skip_git = bool(store_only or b2_only)
        rid = run_id or self.run_id()
        arts = self.walk_artifacts(only_run_id=only_run_id)
        small = [p for p in arts if self.classify(p)[0] == "git"]
        big = [p for p in arts if self.classify(p)[0] != "git"]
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
        if not skip_git:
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
            key = self.store_key(rel, "shared")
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
            base = f"{self.cfg.store_prefix}/latest/"
            entries = {rel: (None, size) for rel, size in self._list_sizes(cli, bucket, base).items()}
        self._backfill_drive_results(cli, entries)
        for rel in self.cfg.whitelist_files:
            if rel in entries or not rel:
                continue
            try:
                head = cli.head_object(Bucket=bucket, Key=self.store_key(rel, "shared"))
                entries[rel] = ("shared", int(head.get("ContentLength") or 0))
            except Exception:
                continue
        self._clean_parts()
        raw_prefs = prefixes
        if not raw_prefs:
            env_p = os.environ.get("VR_RESTORE_PREFIXES", "").strip()
            if env_p:
                raw_prefs = [x.strip() for x in env_p.split(",") if x.strip()]
        tracked_dirs = self._git_helper.git_tracked_result_dirs() if (self.cfg.anti_resurrection and not force) else set()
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
            work.append((rel, self.store_key(rel, rid), target, size or 0))

        if max_bytes is None:
            steps_prefix = f"{self.cfg.store_prefix}/steps/"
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
        key = f"{self.cfg.store_prefix}/runs/{rid}/ckpts/{t}_ckpts.tar.gz"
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
            key = f"{self.cfg.store_prefix}/runs/{rid}/ckpts/{tag}_ckpts.tar.gz"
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
    ap = argparse.ArgumentParser(description="Dual-track Git + Persistent Directory Store Sync")
    ap.add_argument("--workdir", default=os.environ.get("VR_WORKDIR_REPO") or os.getcwd())
    ap.add_argument("--namespace", default=None, help="Object store namespace (e.g. project/v1)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("classify", help="Dry-run: show file classification")

    p = sub.add_parser("push", help="Push small files to git + large files to store")
    p.add_argument("--run-id", default=None)
    p.add_argument("--stage", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--git-only", action="store_true")
    p.add_argument("--store-only", action="store_true")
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
            store_only=args.store_only,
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


__all__ = [
    "DEFAULT_LARGE_EXTS",
    "DEFAULT_WHITELIST_DIRS",
    "DirStoreClient",
    "DualTrackSync",
    "GitSyncHelper",
    "SyncConfig",
    "main",
    "plan_purge",
]


if __name__ == "__main__":
    sys.exit(main())
