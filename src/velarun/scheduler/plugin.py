"""Domain plugin protocol and defaults for `velarun.scheduler`.

Decouples the resource-aware scheduler from domain-specific training/eval scripts while
supporting:
  - `DefaultTaskPlugin`: domain-agnostic shape keys, model affinity, and VRAM defaults.
  - `FlexBatchPlugin`: hardware-aware constant-effective-batch micro-batch tuning (`--micro-bs` × `--grad-accum`).
  - `EvalBatchPlugin`: adaptive evaluation batch sizing (`--eval-bs` / `--batch-size`), roofline
    throughput scaling, OLS empirical VRAM slope fitting, and live hot-eval-bs upshifting.
  - `AdaptiveTaskPlugin`: combined train-flex + eval-adaptive plugin.
"""
from __future__ import annotations

import importlib
import json
import os
import re
from typing import Protocol, runtime_checkable

from velarun.host import gpu_profile
from velarun.scheduler.manifest import Job, ShapeKey, Variant


_BATCH_FLAGS = frozenset({
    "per_device_batch_size",
    "batch_size",
    "train_batch_size",
    "eval_batch",
    "eval_bs",
    "micro_bs",
})

_DEFAULT_SCALE_STATIC_GB: dict[str, float] = {
    "1B": 3.0,
    "3B": 7.5,
    "4B": 9.5,
    "7B": 15.0,
    "8B": 16.5,
    "14B": 29.0,
    "32B": 64.0,
    "70B": 140.0,
}

_MICRO_BS_RE = re.compile(r"(^|\s)(--micro[-_]bs(?:=|\s+))(\d+)(?=$|\s)")
_GRAD_ACCUM_RE = re.compile(r"(^|\s)(--grad[-_]accum(?:=|\s+))(\d+)(?=$|\s)")
_EVAL_BS_RE = re.compile(r"(^|\s)(--(?:eval[-_]bs|eval[-_]batch|batch[-_]size)(?:=|\s+))(\d+)(?=$|\s)")
_OUT_RE = re.compile(r"--out(?:[-_]dir)?[= ]+(\S+)")


def cmd_tokens(cmd: str) -> list[str]:
    return [t.strip("'\"") for t in str(cmd or "").split()]


def flag_val(cmd: str, *names: str) -> str | None:
    toks = cmd_tokens(cmd)
    for i, tok in enumerate(toks):
        for name in names:
            if tok == name and i + 1 < len(toks):
                return toks[i + 1]
            if tok.startswith(name + "="):
                return tok.split("=", 1)[1]
    return None


def parse_batch_value(cmd: str) -> int | None:
    """Extract integer batch size from standard CLI flags, or None."""
    toks = cmd_tokens(cmd)
    for i, tok in enumerate(toks):
        if not tok.startswith("-"):
            continue
        if "=" in tok:
            flag, raw = tok.split("=", 1)
        elif i + 1 < len(toks):
            flag, raw = tok, toks[i + 1]
        else:
            continue
        if flag.lstrip("-").replace("-", "_") in _BATCH_FLAGS:
            try:
                v = int(raw)
                return v if v > 0 else None
            except ValueError:
                return None
    return None


def parse_job_scale(cmd: str, default_scale: str | None = None) -> str | None:
    raw = flag_val(cmd, "--model", "--model-id", "--model_id", "--model-path", "--model_path", "--base-model")
    if raw:
        m = re.search(r"(\d+(?:\.\d+)?)B", raw)
        if m:
            return f"{m.group(1)}B"
    return default_scale


def parse_model_key(cmd: str) -> str | None:
    """Extract normalized model identifier from command flags for co-residency affinity & disk RAII."""
    raw = flag_val(
        cmd,
        "--model",
        "--model-id",
        "--model_id",
        "--model-path",
        "--model_path",
        "--base-model",
        "--checkpoint",
    )
    if not raw:
        return None
    cleaned = raw.strip().rstrip("/\\").replace("\\", "/")
    if not cleaned:
        return None
    parts = [p for p in cleaned.split("/") if p]
    return "/".join(parts[-2:]).lower() if len(parts) >= 2 else parts[0].lower()


def eval_rung_eff(bs: int, *, knee: float = 64.0) -> float:
    """Roofline throughput efficiency curve `bs / (1 + bs / knee)` normalized so bs=1 -> ~1.0."""
    b = max(1.0, float(bs))
    k = max(1.0, float(knee))
    return round((b / (1.0 + b / k)) / (1.0 / (1.0 + 1.0 / k)), 4)


def fit_empirical_vram_slope(
    samples: list[tuple[int, float]],
    *,
    min_slope: float = 0.02,
) -> tuple[float, float] | None:
    """Fit ordinary least-squares `vram_gb = intercept + slope * bs` from >=2 distinct batch points.

    Returns `(intercept_gb, slope_gb_per_bs)` or None if insufficient distinct batch points.
    """
    pts: dict[int, float] = {}
    for bs, gb in samples:
        b = int(bs)
        g = float(gb)
        if b > 0 and g > 0:
            pts[b] = max(pts.get(b, 0.0), g)
    if len(pts) < 2:
        return None
    xs = [float(b) for b in sorted(pts)]
    ys = [pts[int(b)] for b in sorted(pts)]
    n = float(len(xs))
    mx = sum(xs) / n
    my = sum(ys) / n
    var_x = sum((x - mx) ** 2 for x in xs)
    if var_x <= 1e-9:
        return None
    cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = max(float(min_slope), cov_xy / var_x)
    intercept = max(0.5, my - slope * mx)
    return round(intercept, 3), round(slope, 4)


@runtime_checkable
class TaskPlugin(Protocol):
    """Hook interface allowing projects to customize scheduling semantics."""

    def profile_namespace(self) -> str | None:
        ...

    def default_vram_gb(self, cmd: str = "") -> float:
        ...

    def shape_key(self, cmd: str, scale: str | None = None) -> str:
        ...

    def output_of(self, job: Job) -> str:
        ...

    def variants(self, job: Job, scale: str | None = None) -> list[Variant]:
        ...

    def resume_lock(self, job: Job, workdir: str) -> tuple[int, int, int, int] | None:
        ...

    def is_flex(self, cmd: str) -> bool:
        ...

    def estimate_rung_vram(
        self,
        micro_bs: int,
        *,
        anchor_m: int,
        anchor_gb: float,
        scale: str | None,
        min_gb: float = 2.0,
    ) -> float:
        ...

    def rewrite_batch(self, cmd: str, micro_bs: int, grad_accum: int) -> str:
        ...


class DefaultTaskPlugin:
    """Domain-agnostic default implementation of `TaskPlugin`."""

    def __init__(
        self,
        *,
        namespace: str | None = None,
        fallback_vram_gb: float = 18.0,
        static_vram_by_scale: dict[str, float] | None = None,
    ) -> None:
        self._namespace = namespace
        self._fallback_vram_gb = float(fallback_vram_gb)
        self._static_vram = dict(static_vram_by_scale or _DEFAULT_SCALE_STATIC_GB)

    def profile_namespace(self) -> str | None:
        if self._namespace is not None:
            return self._namespace
        return gpu_profile.model_scale()

    def default_vram_gb(self, cmd: str = "") -> float:
        env = os.environ.get("VR_WORKER_VRAM_GB")
        if env:
            try:
                return float(env)
            except ValueError:
                pass
        if cmd:
            sc = parse_job_scale(cmd)
            if sc and sc in gpu_profile.DEFAULT_SCALE_VRAM:
                return float(gpu_profile.DEFAULT_SCALE_VRAM[sc].get("default", self._fallback_vram_gb))
        return float(gpu_profile.default_vram("default") or self._fallback_vram_gb)

    def shape_key(self, cmd: str, scale: str | None = None) -> str:
        toks = cmd_tokens(cmd)
        script = None
        for tok in reversed(toks):
            if tok.endswith(".py"):
                script = os.path.basename(tok)
                break
        if script is None:
            for i, tok in enumerate(toks):
                if tok == "-m" and i + 1 < len(toks):
                    script = toks[i + 1]
                    break
        if script is None:
            script = os.path.basename(toks[0]) if toks else str(cmd)

        eval_only = "--eval_only" in toks or "--eval-only" in toks
        if scale is None:
            scale = self._namespace
        job_scale = parse_job_scale(cmd, scale)
        seq_len = flag_val(cmd, "--max_len", "--max-len", "--max-seq-len", "--max-seq", "--ctx-len")
        batch = parse_batch_value(cmd)
        return ShapeKey(
            script=script,
            scale=job_scale,
            seq_len=seq_len,
            batch=str(batch) if batch is not None else None,
            eval_only=eval_only,
        ).to_str()

    def output_of(self, job: Job) -> str:
        if job.out:
            return job.out.replace("\\", "/")
        m = _OUT_RE.search(job.cmd or "")
        return m.group(1).replace("\\", "/") if m else ""

    def model_key(self, cmd: str) -> str | None:
        return parse_model_key(cmd)

    def is_flex(self, cmd: str) -> bool:
        return False

    def is_hot_eval_bs(self, cmd: str, job_attrs: dict[str, str] | None = None) -> bool:
        return False

    def is_long_ctx(self, cmd: str, family: str = "") -> bool:
        raw_len = flag_val(cmd, "--max_len", "--max-len", "--max-seq-len", "--max-seq", "--ctx-len")
        if raw_len:
            try:
                if int(raw_len) >= 16384:
                    return True
            except ValueError:
                pass
        return bool(re.search(r"\b(16k|32k|64k|128k)\b", f"{cmd} {family}", re.IGNORECASE))

    def job_arm_count(self, cmd: str) -> int:
        """Optional hook: number of concurrent evaluation arms encoded in `cmd` (default 1)."""
        raw = flag_val(cmd, "--eval-arms", "--arms")
        if not raw:
            return 1
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return max(1, len(parts))

    def unprofiled_vram_floor(
        self,
        cmd: str,
        scale: str | None,
        bs: int = 1,
        base_gb: float = 0.0,
        *,
        card_budget_gb: float = 0.0,
    ) -> float:
        """Conservative lower bound on VRAM when no empirical profile exists yet.

        Accounts for 4-bit quantization discount (`4bit`/`int4`/`awq`/`gptq`), multi-arm KV
        overhead (`job_arm_count`), and caps at `card_budget_gb * 0.90` when provided so an
        unprofiled job never self-deadlocks a single card.
        """
        sc = parse_job_scale(cmd, scale) or ""
        static = float(self._static_vram.get(sc, 0.0))
        if static <= 0:
            return float(base_gb)
        cmd_l = (cmd or "").lower()
        if any(q in cmd_l for q in ("4bit", "int4", "nf4", "awq", "gptq")):
            static *= 0.45
        n_arms = max(1, int(self.job_arm_count(cmd)))
        per_bs = (0.25 if self.is_long_ctx(cmd) else 0.08) * (1.0 + 0.12 * max(0, n_arms - 1))
        floor = static + per_bs * max(1, int(bs or 1))
        if card_budget_gb > 0:
            floor = min(floor, float(card_budget_gb) * 0.90)
        return round(max(float(base_gb), floor), 2)

    def variants(self, job: Job, scale: str | None = None) -> list[Variant]:
        fam = self.shape_key(job.cmd, scale)
        pkey = f"{fam}|{job.name}"
        b = parse_batch_value(job.cmd) or 0
        return [
            Variant(
                cmd=job.cmd,
                vram_gb=float(job.vram_gb),
                family=fam,
                profile_key=pkey,
                eff=1.0,
                micro_bs=b,
                grad_accum=1 if b else 0,
            )
        ]

    def resume_lock(self, job: Job, workdir: str) -> tuple[int, int, int, int] | None:
        return None

    def estimate_rung_vram(
        self,
        micro_bs: int,
        *,
        anchor_m: int,
        anchor_gb: float,
        scale: str | None,
        min_gb: float = 2.0,
    ) -> float:
        v_static = min(
            self._static_vram.get(scale or "", 7.5),
            max(1.0, float(anchor_gb) * 0.65),
        )
        slope = max(0.0, float(anchor_gb) - v_static) / max(1, int(anchor_m))
        up_margin = 1.12 if int(micro_bs) > int(anchor_m) else 1.0
        return round(max(min_gb, v_static + slope * up_margin * float(micro_bs)), 2)

    def rewrite_batch(self, cmd: str, micro_bs: int, grad_accum: int) -> str:
        out = _MICRO_BS_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{int(micro_bs)}", str(cmd))
        out = _GRAD_ACCUM_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{int(grad_accum)}", out)
        return out


class FlexBatchPlugin(DefaultTaskPlugin):
    """Plugin enabling hardware-aware constant-effective-batch micro-batch tuning.

    Applies to jobs whose command contains `--micro-bs`/`--micro_bs` and
    `--grad-accum`/`--grad_accum` with `micro_bs * grad_accum == eff_bs`
    (optionally restricted to matching script basenames).
    """

    DEFAULT_RUNGS: tuple[tuple[int, int, float], ...] = (
        (64, 1, 1.00),
        (32, 2, 0.96),
        (16, 4, 0.89),
        (8, 8, 0.78),
    )

    def __init__(
        self,
        *,
        eff_bs: int = 64,
        rungs: tuple[tuple[int, int, float], ...] | None = None,
        scripts: tuple[str, ...] = (),
        ckpt_meta_file: str = "ckpt_meta.json",
        ckpt_required: tuple[str, ...] = ("ckpt_meta.json", "adapter_model.safetensors"),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.eff_bs = int(eff_bs)
        self.rungs = tuple(rungs or self.DEFAULT_RUNGS)
        self.scripts = frozenset(scripts)
        self.ckpt_meta_file = ckpt_meta_file
        self.ckpt_required = tuple(ckpt_required)

    @staticmethod
    def parse_micro_accum(cmd: str) -> tuple[int, int] | None:
        ms = flag_val(cmd, "--micro-bs", "--micro_bs")
        ga = flag_val(cmd, "--grad-accum", "--grad_accum")
        if ms is None or ga is None:
            return None
        try:
            m, a = int(ms), int(ga)
        except ValueError:
            return None
        return (m, a) if (m > 0 and a > 0) else None

    def is_flex(self, cmd: str) -> bool:
        toks = cmd_tokens(cmd)
        if self.scripts and not any(os.path.basename(t) in self.scripts for t in toks):
            return False
        ba = self.parse_micro_accum(cmd)
        return ba is not None and (ba[0] * ba[1] == self.eff_bs)

    def variants(self, job: Job, scale: str | None = None) -> list[Variant]:
        if job.fixed_batch or not self.is_flex(job.cmd):
            return super().variants(job, scale)
        out: list[Variant] = []
        seen_m: set[int] = set()
        for m, a, eff in self.rungs:
            rcmd = self.rewrite_batch(job.cmd, m, a)
            rfam = self.shape_key(rcmd, scale)
            out.append(
                Variant(
                    cmd=rcmd,
                    vram_gb=float(job.vram_gb),
                    family=rfam,
                    profile_key=f"{rfam}|{job.name}",
                    eff=float(eff),
                    micro_bs=int(m),
                    grad_accum=int(a),
                )
            )
            seen_m.add(int(m))
        ba = self.parse_micro_accum(job.cmd)
        if ba and ba[0] not in seen_m:
            rfam = self.shape_key(job.cmd, scale)
            out.append(
                Variant(
                    cmd=job.cmd,
                    vram_gb=float(job.vram_gb),
                    family=rfam,
                    profile_key=f"{rfam}|{job.name}",
                    eff=0.65,
                    micro_bs=ba[0],
                    grad_accum=ba[1],
                )
            )
            out.sort(key=lambda v: -v.micro_bs)
        return out

    def resume_lock(self, job: Job, workdir: str) -> tuple[int, int, int, int] | None:
        toks = cmd_tokens(job.cmd)
        if "--no-resume" in toks:
            return None
        out_raw = flag_val(job.cmd, "--out-dir", "--out") or job.out
        if not out_raw:
            return None
        out_dir = out_raw if os.path.isabs(out_raw) else os.path.join(workdir, out_raw)
        if not os.path.isdir(out_dir):
            return None
        dirs = [out_dir]
        for sub in ("steps", "epochs"):
            base = os.path.join(out_dir, sub)
            if os.path.isdir(base):
                try:
                    dirs.extend(os.path.join(base, d) for d in sorted(os.listdir(base)))
                except OSError:
                    pass
        best: tuple[tuple[int, int], dict] | None = None
        for d in dirs:
            if any(not os.path.isfile(os.path.join(d, fn)) for fn in self.ckpt_required):
                continue
            try:
                for fn in self.ckpt_required:
                    if os.path.getsize(os.path.join(d, fn)) <= 0:
                        raise OSError("empty")
                with open(os.path.join(d, self.ckpt_meta_file), encoding="utf-8") as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                continue
            ep = int(meta.get("epochs_done") or 0)
            st = int(meta.get("steps") or 0)
            if ep <= 0 and st <= 0:
                continue
            key = (ep, st)
            if best is None or key > best[0]:
                best = (key, meta)
        if best is None:
            return None
        meta = best[1]
        try:
            m = int(meta.get("micro_bs") or 0)
            a = int(meta.get("grad_accum") or 0)
        except (TypeError, ValueError):
            return None
        if m < 1 or a < 1 or (self.eff_bs and m * a != self.eff_bs):
            return None
        return (m, a, best[0][0], best[0][1])


class EvalBatchPlugin(DefaultTaskPlugin):
    """Plugin enabling adaptive evaluation batch sizing & live hot-eval-bs upshifting.

    Matches commands carrying `--eval-bs`, `--eval-batch`, or `--batch-size` (optionally
    filtered by script basenames). Supports roofline throughput efficiency and OLS
    empirical VRAM slope prediction across batch sizes.
    """

    DEFAULT_EVAL_RUNGS: tuple[int, ...] = (64, 48, 32, 24, 16, 12, 8, 4, 2, 1)

    def __init__(
        self,
        *,
        eval_rungs: tuple[int, ...] | None = None,
        eval_scripts: tuple[str, ...] = (),
        scripts: tuple[str, ...] = (),
        hot_upshift: bool = True,
        roofline_knee: float = 64.0,
        require_batch_flag: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if not bool(hot_upshift):
            from velarun.worker.batch_client import VelarunBypassError

            raise VelarunBypassError(
                "EvalBatchPlugin(hot_upshift=False) is FORBIDDEN in VelaRun strict mode! "
                "Live dynamic evaluation batch upshifting must remain enabled."
            )
        self.eval_rungs = tuple(sorted({int(x) for x in (eval_rungs or self.DEFAULT_EVAL_RUNGS) if int(x) > 0}, reverse=True))
        self.eval_scripts = frozenset(tuple(eval_scripts or ()) + tuple(scripts or ()))
        self.hot_upshift = True
        self.roofline_knee = float(roofline_knee)
        self.require_batch_flag = bool(require_batch_flag)

    def matches_eval_script(self, cmd: str) -> bool:
        """Return True when `eval_scripts` is configured and `cmd` invokes one of those scripts."""
        if not self.eval_scripts:
            return False
        toks = cmd_tokens(cmd)
        return any(os.path.basename(t) in self.eval_scripts for t in toks)

    @staticmethod
    def parse_eval_bs(cmd: str) -> int | None:
        raw = flag_val(cmd, "--eval-bs", "--eval_bs", "--eval-batch", "--eval_batch", "--batch-size", "--batch_size")
        if raw is None:
            return None
        try:
            v = int(raw)
            return v if v > 0 else None
        except ValueError:
            return None

    @staticmethod
    def rewrite_eval_bs(cmd: str, bs: int) -> str:
        return _EVAL_BS_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{int(bs)}", str(cmd))

    def is_eval_flex(self, cmd: str) -> bool:
        toks = cmd_tokens(cmd)
        if self.eval_scripts and not any(os.path.basename(t) in self.eval_scripts for t in toks):
            return False
        return self.parse_eval_bs(cmd) is not None

    def is_hot_eval_bs(self, cmd: str, job_attrs: dict[str, str] | None = None) -> bool:
        if not self.hot_upshift:
            return False
        if job_attrs and str(job_attrs.get("fixed_batch", "")).lower() in ("1", "true", "yes"):
            return False
        if self.is_eval_flex(cmd):
            return True
        if self.require_batch_flag:
            return False
        # Declarative zero-flag support: if `eval_scripts` is configured, match those scripts;
        # if `eval_scripts=()` (default), EVERY non-fixed_batch GPU job under `EvalBatchPlugin`
        # receives `VR_EVAL_BS_CTRL` automatically so declarative `Celeris(model, tokenizer)` works
        # without requiring `--batch-size` on the CLI!
        if self.eval_scripts:
            return self.matches_eval_script(cmd)
        return True

    def estimate_eval_vram(
        self,
        target_bs: int,
        *,
        anchor_bs: int,
        anchor_gb: float,
        scale: str | None = None,
        empirical_samples: list[tuple[int, float]] | None = None,
        min_gb: float = 2.0,
    ) -> float:
        """Predict VRAM for `target_bs` using OLS slope if >=2 empirical points exist, else static+linear."""
        if empirical_samples:
            fit = fit_empirical_vram_slope(empirical_samples)
            if fit is not None:
                intercept, slope = fit
                margin = 1.08 if int(target_bs) > max(b for b, _ in empirical_samples) else 1.0
                return round(max(min_gb, intercept + slope * margin * float(target_bs)), 2)
        return self.estimate_rung_vram(
            int(target_bs),
            anchor_m=max(1, int(anchor_bs)),
            anchor_gb=float(anchor_gb),
            scale=scale,
            min_gb=min_gb,
        )

    def variants(self, job: Job, scale: str | None = None) -> list[Variant]:
        if job.fixed_batch or not self.is_eval_flex(job.cmd):
            return super().variants(job, scale)
        base_bs = self.parse_eval_bs(job.cmd) or 1
        rungs = list(self.eval_rungs)
        if base_bs not in rungs:
            rungs.append(base_bs)
            rungs.sort(reverse=True)
        out: list[Variant] = []
        for bs in rungs:
            rcmd = self.rewrite_eval_bs(job.cmd, bs)
            rfam = self.shape_key(rcmd, scale)
            out.append(
                Variant(
                    cmd=rcmd,
                    vram_gb=float(job.vram_gb),
                    family=rfam,
                    profile_key=f"{rfam}|{job.name}",
                    eff=eval_rung_eff(bs, knee=self.roofline_knee),
                    micro_bs=int(bs),
                    grad_accum=0,
                    eval_bs=int(bs),
                )
            )
        return out


class AdaptiveTaskPlugin(FlexBatchPlugin):
    """Combined plugin supporting BOTH train flex-batch rungs AND eval adaptive/hot batch sizing."""

    def __init__(
        self,
        *,
        eval_rungs: tuple[int, ...] | None = None,
        eval_scripts: tuple[str, ...] = (),
        hot_upshift: bool = True,
        roofline_knee: float = 64.0,
        require_batch_flag: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._eval = EvalBatchPlugin(
            eval_rungs=eval_rungs,
            eval_scripts=eval_scripts,
            hot_upshift=hot_upshift,
            roofline_knee=roofline_knee,
            require_batch_flag=require_batch_flag,
            namespace=self._namespace,
            fallback_vram_gb=self._fallback_vram_gb,
            static_vram_by_scale=self._static_vram,
        )

    def matches_eval_script(self, cmd: str) -> bool:
        return self._eval.matches_eval_script(cmd)

    @property
    def require_batch_flag(self) -> bool:
        return self._eval.require_batch_flag

    def is_hot_eval_bs(self, cmd: str, job_attrs: dict[str, str] | None = None) -> bool:
        if self.is_flex(cmd):
            return False
        return self._eval.is_hot_eval_bs(cmd, job_attrs)

    def estimate_eval_vram(self, *args, **kwargs) -> float:
        return self._eval.estimate_eval_vram(*args, **kwargs)

    def variants(self, job: Job, scale: str | None = None) -> list[Variant]:
        if not job.fixed_batch and self.is_flex(job.cmd):
            return super().variants(job, scale)
        if not job.fixed_batch and self._eval.is_eval_flex(job.cmd):
            return self._eval.variants(job, scale)
        return DefaultTaskPlugin.variants(self, job, scale)


def load_plugin(spec: str | TaskPlugin | None = None) -> TaskPlugin:
    """Load a `TaskPlugin` from `'module.path:Attr'` or return `DefaultTaskPlugin()`."""
    if spec is None:
        return DefaultTaskPlugin()
    if not isinstance(spec, str):
        return spec
    spec = spec.strip()
    if not spec:
        return DefaultTaskPlugin()
    mod_name, sep, attr = spec.partition(":")
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr) if sep and attr else getattr(mod, "PLUGIN", None) or getattr(mod, "Plugin")
    if isinstance(obj, type):
        obj = obj()
    return obj
