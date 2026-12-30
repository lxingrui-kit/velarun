"""Git push, multi-pod rebase/reset retry, stale lock cleanup, and salvage helpers."""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import TYPE_CHECKING

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from velarun.storage.sync import DualTrackSync

_PUSH_DENY_BASENAMES = frozenset({".notify_env", ".colab_env", ".vr_colab_env", ".restore.pid"})
_GIT_LOCK_PAT = ("index.lock", "cannot lock ref", "Unable to create")


class GitSyncHelper:
    """Encapsulates all Git operations, locking, preflight alignment, and salvage fallbacks."""

    def __init__(self, sync: DualTrackSync) -> None:
        self._sync = sync

    @property
    def root(self) -> str:
        return self._sync.root

    @property
    def cfg(self):
        return self._sync.cfg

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
        self.clear_stale_git_locks()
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
            self.git("config", "user.email", self._sync.env("VR_GIT_EMAIL", self.cfg.git_email) or self.cfg.git_email)
        if not self.git("config", "user.name", check=False).stdout.strip():
            self.git("config", "user.name", self._sync.env("VR_GIT_USER", self.cfg.git_user) or self.cfg.git_user)

    def ensure_git_remote(self) -> None:
        r = self.git("remote", "get-url", "origin", check=False)
        if r.returncode == 0 and r.stdout.strip():
            return
        token = self._sync.env("GITHUB_TOKEN", required=True)
        repo = self.cfg.git_repo or self._sync.env("VR_GIT_REPO", required=True)
        self.git("remote", "add", "origin", f"https://x-access-token:{token}@github.com/{repo}.git")

    def _pushable(self, files: list[str]) -> list[str]:
        out: list[str] = []
        for f in files:
            f_norm = str(f).replace("\\", "/")
            if "/.upq/" in f_norm or "/.utq/" in f_norm:
                continue
            if self._sync._is_excluded(f_norm):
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

    def _volume_dir(self, name: str) -> str:
        base = (
            self._sync.store_dir()
            or os.environ.get("VR_WORKDIR")
            or os.path.dirname(self.root)
            or self.root
        )
        d = os.path.join(base, name)
        os.makedirs(d, exist_ok=True)
        return d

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
        token = self._sync.env("GITHUB_TOKEN")
        repo = self.cfg.git_repo or self._sync.env("VR_GIT_REPO")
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
        if self._sync.store_configured(write=True):
            try:
                cli = self._sync.client()
                wcli = getattr(cli, "write_target", cli)
                bucket = self._sync.store_bucket()
                key = f"{self.cfg.store_prefix}/git-fallback/{rid or 'run'}/{os.path.basename(path)}"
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
            actual = f"{tag}-{self._sync.run_id()}"
        if self.git("rev-parse", "-q", "--verify", f"refs/tags/{actual}", check=False).returncode != 0:
            if self.git("tag", "-a", actual, "-m", msg, check=False).returncode != 0:
                return False
        return self.git("push", "origin", f"refs/tags/{actual}", check=False, timeout=180).returncode == 0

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

    def git_tracked_set(self, prefix: str = "results") -> set[str]:
        if not os.path.isdir(os.path.join(self.root, ".git")):
            return set()
        r = self.git("ls-files", "--", prefix, check=False)
        if r.returncode != 0:
            return set()
        return {ln.strip().replace("\\", "/") for ln in (r.stdout or "").splitlines() if ln.strip()}

    def git_tracked_result_dirs(self) -> set[str]:
        tracked = self.git_tracked_set("results")
        dirs: set[str] = set()
        for rel in tracked:
            parts = rel.split("/")
            if len(parts) >= 3 and parts[0] == "results":
                dirs.add(f"results/{parts[1]}")
        return dirs


__all__ = ["GitSyncHelper"]
