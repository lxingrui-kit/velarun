"""Job manifest parsing, validation, and serialization.

Manifest TSV format (2, 3, or 4 columns):
    <name>\\t<cmd>
    <name>\\t<vram_gb>\\t<cmd>
    <name>\\t<vram_gb>\\t<cmd>\\t<attrs>

Supported 4th-column `;`-separated attributes:
    wait=<comma-separated paths>   Files that must exist before admission.
    after=<comma-separated jobs>   Upstream producer job names.
    cpu=1|0|true|false             Pure-CPU task (bypasses GPU pool; allows vram=0).
    exclusive=1|0|true|false       Dedicated GPU card (cannot co-reside with other GPU jobs).
    fixed_batch=1|0|true|false     Disable dynamic eval/flex batch upshifting for this job.
    host_ram=<float>               Estimated host RAM footprint in GiB (for RAM vector bin-packing).
    out=<path>                     Declared output path/dir for automatic DAG edge inference.
    done=<comma-separated paths>   Post-run verification files (must exist & be non-empty).
    group=<name>                   Resource group tag (for per-group caps / reporting / NO-GO scope).
    resident_group=<model_id>      Model/resident group tag for 1-process zero-copy weight sharing.
    entry=<pkg.mod:func>           Python task entrypoint for native Scheduler resident coalescing.
    stream_entry=<pkg.mod:func>    Python builder returning `StreamTaskSpec` for zero-tail fused continuous batching.
    loader=<pkg.mod:func>          Optional model loader for `entry=` / `stream_entry=` jobs (defaults to HF auto loader).
    mpc=<int>                      Per-card concurrency cap override for this job (0=unlimited).
    nogo_scope=run|group|job       Default scope if this job emits a dynamic NO-GO signal (rc=87).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Callable, Iterable


_BOOL_TRUE = {"1", "true", "yes", "on"}
_BOOL_ALL = _BOOL_TRUE | {"0", "false", "no", "off"}
_KNOWN_ATTRS = frozenset({
    "wait",
    "after",
    "cpu",
    "exclusive",
    "fixed_batch",
    "host_ram",
    "out",
    "done",
    "group",
    "resident_group",
    "entry",
    "stream_entry",
    "loader",
    "mpc",
    "nogo_scope",
})


class ManifestError(ValueError):
    """Raised when a manifest file or job definition is invalid."""


@dataclass(frozen=True)
class ShapeKey:
    """Normalized workload shape key for VRAM and throughput profiling."""

    script: str
    scale: str | None = None
    seq_len: str | None = None
    batch: str | None = None
    eval_only: bool = False
    extra: tuple[str, ...] = ()

    def to_str(self) -> str:
        base = f"{self.script}#eval" if self.eval_only else self.script
        parts = [base]
        if self.scale and self.scale != "unknown":
            parts.append(self.scale)
        if self.seq_len:
            parts.append(f"L{self.seq_len}")
        if self.batch:
            parts.append(f"B{self.batch}")
        parts.extend(x for x in self.extra if x)
        return "|".join(parts)

    def __str__(self) -> str:
        return self.to_str()


@dataclass(frozen=True)
class Variant:
    """One executable batch/resource configuration of a job."""

    cmd: str
    vram_gb: float
    family: str
    profile_key: str
    eff: float = 1.0
    micro_bs: int = 0
    grad_accum: int = 0
    eval_bs: int = 0

    @property
    def m(self) -> int:
        return self.micro_bs

    @property
    def a(self) -> int:
        return self.grad_accum


def _split_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [x.strip().replace("\\", "/") for x in str(raw).split(",") if x.strip()]


@dataclass
class Job:
    """Normalized job entry parsed from a manifest or constructed in Python."""

    name: str
    cmd: str = ""
    vram_gb: float = 18.0
    wait: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    cpu: bool = False
    exclusive: bool = False
    fixed_batch: bool = False
    host_ram_gb: float = 0.0
    out: str = ""
    done: list[str] = field(default_factory=list)
    group: str = ""
    resident_group: str = ""
    entry: str = ""
    stream_entry: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    loader: str = ""
    mpc: int | None = None
    nogo_scope: str = ""
    nogo_gate: Callable[[dict[str, Any]], Any] | None = field(default=None, repr=False, compare=False)
    attrs: dict[str, str] = field(default_factory=dict)

    def to_tuple(self) -> tuple[str, float, str]:
        return (self.name, float(self.vram_gb), self.cmd)

    def to_attr_dict(self) -> dict[str, str]:
        d = dict(self.attrs)
        if self.wait and "wait" not in d:
            d["wait"] = ",".join(self.wait)
        if self.after and "after" not in d:
            d["after"] = ",".join(self.after)
        if self.cpu and "cpu" not in d:
            d["cpu"] = "1"
        if self.exclusive and "exclusive" not in d:
            d["exclusive"] = "1"
        if self.fixed_batch and "fixed_batch" not in d:
            d["fixed_batch"] = "1"
        if self.host_ram_gb > 0 and "host_ram" not in d:
            d["host_ram"] = f"{self.host_ram_gb:g}"
        if self.out and "out" not in d:
            d["out"] = self.out
        if self.done and "done" not in d:
            d["done"] = ",".join(self.done)
        if self.group and "group" not in d:
            d["group"] = self.group
        if self.resident_group and "resident_group" not in d:
            d["resident_group"] = self.resident_group
        if self.entry and "entry" not in d:
            d["entry"] = self.entry
        if self.stream_entry and "stream_entry" not in d:
            d["stream_entry"] = self.stream_entry
        if self.loader and "loader" not in d:
            d["loader"] = self.loader
        if self.mpc is not None and "mpc" not in d:
            d["mpc"] = str(self.mpc)
        if self.nogo_scope and "nogo_scope" not in d:
            d["nogo_scope"] = str(self.nogo_scope)
        return d

    def format_attrs(self) -> str:
        parts: list[str] = []
        if self.wait:
            parts.append("wait=" + ",".join(self.wait))
        if self.after:
            parts.append("after=" + ",".join(self.after))
        if self.cpu:
            parts.append("cpu=1")
        if self.exclusive:
            parts.append("exclusive=1")
        if self.fixed_batch:
            parts.append("fixed_batch=1")
        if self.host_ram_gb > 0:
            parts.append(f"host_ram={self.host_ram_gb:g}")
        if self.out:
            parts.append("out=" + self.out)
        if self.done:
            parts.append("done=" + ",".join(self.done))
        if self.group:
            parts.append("group=" + self.group)
        if self.resident_group:
            parts.append("resident_group=" + self.resident_group)
        if self.entry:
            parts.append("entry=" + self.entry)
        if self.stream_entry:
            parts.append("stream_entry=" + self.stream_entry)
        if self.loader:
            parts.append("loader=" + self.loader)
        if self.mpc is not None:
            parts.append("mpc=" + str(self.mpc))
        if self.nogo_scope:
            parts.append("nogo_scope=" + str(self.nogo_scope))
        return ";".join(parts)

    def to_tsv_line(self) -> str:
        attr_str = self.format_attrs()
        cols = [self.name, f"{float(self.vram_gb):g}", self.cmd or ("-" if (self.entry or self.stream_entry) else "")]
        if attr_str:
            cols.append(attr_str)
        return "\t".join(cols)


class Manifest:
    """In-memory collection of validated `Job` objects with TSV I/O."""

    def __init__(self, jobs: Iterable[Job] = ()) -> None:
        self.jobs: list[Job] = []
        self._by_name: dict[str, Job] = {}
        for job in jobs:
            self.add(job)

    def add(self, job: Job) -> None:
        if not job.name or (not job.cmd and not job.entry and not job.stream_entry):
            raise ManifestError(f"Job name and one of cmd/entry/stream_entry must be non-empty: {job!r}")
        if job.entry and ":" not in str(job.entry):
            raise ManifestError(f"Job {job.name!r} entry must be 'module:func', got {job.entry!r}")
        if job.stream_entry and ":" not in str(job.stream_entry):
            raise ManifestError(f"Job {job.name!r} stream_entry must be 'module:func', got {job.stream_entry!r}")
        if job.loader and ":" not in str(job.loader):
            raise ManifestError(f"Job {job.name!r} loader must be 'module:func', got {job.loader!r}")
        if job.name in self._by_name:
            raise ManifestError(f"Duplicate job name: {job.name!r}")
        if job.vram_gb < 0 or (job.vram_gb <= 0 and not job.cpu):
            raise ManifestError(
                f"Job {job.name!r} vram_gb must be > 0 (or set cpu=1): {job.vram_gb}"
            )
        if job.host_ram_gb < 0:
            raise ManifestError(f"Job {job.name!r} host_ram_gb must be >= 0: {job.host_ram_gb}")
        self.jobs.append(job)
        self._by_name[job.name] = job

    def __len__(self) -> int:
        return len(self.jobs)

    def __iter__(self):
        return iter(self.jobs)

    def get(self, name: str) -> Job | None:
        return self._by_name.get(name)

    def names(self) -> list[str]:
        return [j.name for j in self.jobs]

    def resident_groups(self) -> dict[str, list[Job]]:
        """Group jobs sharing a non-empty `resident_group` tag in manifest order (for `ResidentChainRunner`)."""
        groups: dict[str, list[Job]] = {}
        for j in self.jobs:
            if j.resident_group:
                groups.setdefault(j.resident_group, []).append(j)
        return groups

    def as_tuples_and_attrs(self) -> tuple[list[tuple[str, float, str]], dict[str, dict[str, str]]]:
        tuples = [j.to_tuple() for j in self.jobs]
        attrs = {j.name: j.to_attr_dict() for j in self.jobs if j.to_attr_dict()}
        return tuples, attrs

    def to_tsv(self) -> str:
        return "\n".join(j.to_tsv_line() for j in self.jobs) + ("\n" if self.jobs else "")

    def write(self, path: str) -> str:
        from velarun._primitives import atomic_write_text

        atomic_write_text(path, self.to_tsv())
        return path

    @classmethod
    def parse(cls, path: str, default_vram: float = 18.0) -> "Manifest":
        jobs: list[Job] = []
        seen: dict[str, int] = {}
        with open(path, encoding="utf-8") as f:
            for ln, raw in enumerate(f, 1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t", 3)
                if len(parts) < 2:
                    raise ManifestError(f"{path}:{ln} missing <TAB> separator: {line[:80]}")
                name = parts[0].strip()
                gate: dict[str, str] = {}
                cpu_flag = False
                exclusive_flag = False
                fixed_batch_flag = False
                host_ram_gb = 0.0
                wait_list: list[str] = []
                after_list: list[str] = []
                done_list: list[str] = []
                out_path = ""
                group = ""
                resident_group = ""
                entry_spec = ""
                stream_entry_spec = ""
                loader_spec = ""
                mpc: int | None = None
                nogo_scope = ""

                if len(parts) >= 4:
                    for kv in parts[3].split(";"):
                        if not kv.strip():
                            continue
                        k, sep, v = kv.partition("=")
                        k = k.strip()
                        if k not in _KNOWN_ATTRS:
                            known_str = "/".join(sorted(_KNOWN_ATTRS))
                            raise ManifestError(
                                f"{path}:{ln} unknown attribute {k!r} in column 4 (supported: {known_str})"
                            )
                        val_str = v.strip()
                        if k in ("cpu", "exclusive", "fixed_batch"):
                            bval = "1" if not sep else val_str.lower()
                            if bval not in _BOOL_ALL:
                                raise ManifestError(
                                    f"{path}:{ln} {k}= must be boolean (1/0/true/false): {v[:40]!r}"
                                )
                            flag = bval in _BOOL_TRUE
                            if k == "cpu":
                                cpu_flag = flag
                            elif k == "exclusive":
                                exclusive_flag = flag
                            else:
                                fixed_batch_flag = flag
                            gate[k] = "1" if flag else "0"
                        elif k == "host_ram":
                            try:
                                host_ram_gb = float(val_str)
                                if host_ram_gb < 0:
                                    raise ValueError("negative")
                            except ValueError as exc:
                                raise ManifestError(
                                    f"{path}:{ln} host_ram= must be a non-negative number: {v[:40]!r}"
                                ) from exc
                            gate[k] = val_str
                        elif k == "mpc":
                            try:
                                mpc = int(val_str)
                                if mpc < 0:
                                    raise ValueError("negative")
                            except ValueError as exc:
                                raise ManifestError(
                                    f"{path}:{ln} mpc= must be a non-negative integer: {v[:40]!r}"
                                ) from exc
                            gate[k] = val_str
                        elif k == "wait":
                            wait_list = _split_csv(val_str)
                            gate[k] = val_str
                        elif k == "after":
                            after_list = _split_csv(val_str)
                            gate[k] = val_str
                        elif k == "done":
                            done_list = _split_csv(val_str)
                            gate[k] = val_str
                        elif k == "out":
                            out_path = val_str.replace("\\", "/")
                            gate[k] = out_path
                        elif k == "group":
                            group = val_str
                            gate[k] = val_str
                        elif k == "resident_group":
                            resident_group = val_str
                            gate[k] = val_str
                        elif k == "entry":
                            if ":" not in val_str:
                                raise ManifestError(
                                    f"{path}:{ln} entry= must be 'module:func': {v[:40]!r}"
                                )
                            entry_spec = val_str
                            gate[k] = val_str
                        elif k == "stream_entry":
                            if ":" not in val_str:
                                raise ManifestError(
                                    f"{path}:{ln} stream_entry= must be 'module:func': {v[:40]!r}"
                                )
                            stream_entry_spec = val_str
                            gate[k] = val_str
                        elif k == "loader":
                            if ":" not in val_str:
                                raise ManifestError(
                                    f"{path}:{ln} loader= must be 'module:func': {v[:40]!r}"
                                )
                            loader_spec = val_str
                            gate[k] = val_str
                        elif k == "nogo_scope":
                            ns = val_str.lower()
                            if ns not in ("run", "group", "job"):
                                raise ManifestError(
                                    f"{path}:{ln} nogo_scope= must be one of run/group/job: {v[:40]!r}"
                                )
                            nogo_scope = ns
                            gate[k] = ns
                    parts = parts[:3]

                if len(parts) == 2:
                    vram = 0.0 if cpu_flag else float(default_vram)
                    cmd = parts[1].strip()
                else:
                    col2 = parts[1].strip()
                    if col2 == "":
                        vram = 0.0 if cpu_flag else float(default_vram)
                    else:
                        try:
                            vram = float(col2)
                        except ValueError as exc:
                            raise ManifestError(
                                f"{path}:{ln} column 2 must be numeric VRAM GiB: {parts[1][:40]!r}"
                            ) from exc
                    cmd = parts[2].strip()
                    if (entry_spec or stream_entry_spec) and cmd == "-":
                        cmd = ""

                if not name or (not cmd and not entry_spec and not stream_entry_spec):
                    raise ManifestError(f"{path}:{ln} empty job name or command/entry: {line[:80]}")
                if vram < 0 or (vram <= 0 and not cpu_flag):
                    raise ManifestError(
                        f"{path}:{ln} vram_gb must be > 0 (or set cpu=1): {vram}"
                    )
                if name in seen:
                    raise ManifestError(
                        f"{path}:{ln} duplicate job name {name!r} (first seen at line {seen[name]})"
                    )
                seen[name] = ln
                jobs.append(
                    Job(
                        name=name,
                        cmd=cmd,
                        vram_gb=vram,
                        wait=wait_list,
                        after=after_list,
                        cpu=cpu_flag,
                        exclusive=exclusive_flag,
                        fixed_batch=fixed_batch_flag,
                        host_ram_gb=host_ram_gb,
                        out=out_path,
                        done=done_list,
                        group=group,
                        resident_group=resident_group,
                        entry=entry_spec,
                        stream_entry=stream_entry_spec,
                        loader=loader_spec,
                        mpc=mpc,
                        nogo_scope=nogo_scope,
                        attrs=gate,
                    )
                )
        if not jobs:
            raise ManifestError(f"{path} contains no runnable jobs")
        return cls(jobs)
