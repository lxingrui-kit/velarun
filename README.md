# VelaRun

> **Zero-dependency cloud GPU orchestration, multi-dimensional DAG scheduling, live dynamic batching, zero-touch profiling, dual-track sync, and auto-shutdown runtime for Vast.ai, RunPod, and Google Colab Pro+.**
>
> **Status**: Actively used and evolving open-source cloud GPU runtime (MIT License). **GitHub Issues are open** for bug reports, questions, and feature discussions (best-effort responses), and forks/adaptations are always welcome.
>
> Looking for HF-native LLM/VLM inference acceleration (Full/Piecewise CUDA Graph, PagedRadix KV, Triton/FlashInfer, 3D M-RoPE)? See our companion engine **[Celeris](https://github.com/lxingrui/celeris)** — `VelaRun` orchestrates any workload (SFT training, vLLM, SGLang, or Celeris) with zero coupling.

---

## Core Capabilities

- **Multi-GPU & Multi-Lane Resource Scheduler (`velarun.scheduler` / `vr-par`)**:
  - Pareto beam-search (`beam_width=128`) vector bin-packing across per-GPU live NVML VRAM (per-SID attribution via `smi_apps` + `sid_of`), Host RAM (cgroup v1/v2 with reclaimable `inactive_file`), CPU core quota, HBM bandwidth contention curve, `exclusive=1` dedicated cards, `group_caps`, and model co-residency affinity.
  - **Pure In-Memory JIT VRAM Tuning (Zero Cross-Run Profile Pollution)**: starts clean every run with live NVML telemetry + `hot_ctrl` upshifting and OOM bracket learning purely in memory (no stale `vram_profile.json` or `perf_profile.json` written or loaded by default; explicit opt-in via `--persist-vram-profile` / `--persist-perf-profile`).
  - **Live Dynamic Eval Batch Upshifting (`hot_ctrl` + `EvalBatchController`)**: headroom-scaled stabilization window (`18s–45s`), `8x/4x/2x/1.5x/1.25x` fast-jump + binary bisection inside OOM brackets, OLS empirical VRAM slope prediction, regression-only throughput saturation guard, and sustained-headroom cooldown reprobe (prevents outlier-OOM `bs=1` lock-in).
  - **Resilience & Budget Guards**: `rc=85` graceful session deadline drain (`VR_SESSION_DEADLINE_TS`), `rc=137` Host-RAM SIGKILL clean rung step-down, `rc=86` FlashAttention eviction solo retry, `EtaOverrunGuard`, 2-tier disk warn/abort (`rc=3`), and warm OOM context restore.
- **Worker Runtime & TCP-CUBIC OOM Backoff (`velarun.worker`)**:
  - `EvalBatchClient` speaking the unified control/ack IPC protocol with gentle bracket-midpoint / `0.75x` / `0.5x` CUDA OOM rollback, atomic JSON/text writes, exact pure-Python `wilson_ci` / `exact_mcnemar_two_sided`, and lazy-torch `probe_cuda_flash_attn` / `flash_attn_guard`.
- **Vast.ai, RunPod & Colab Pro+ Lifecycle (`velarun.host` / `vr-pod`, `vr-watchdog`, `vr-warm-state`)**:
  - Automatic platform detection, CLI + REST API `destroy`/`stop` auto-shutdown so finished or failed pods never burn idle billing, ephemeral `/tmp` warm state across container restarts, and single-core host CPU responsiveness benchmarking (`cpu_single_core_bench`).
- **High-Speed HF Downloader & Async Prefetcher (`velarun.models`)**:
  - `hf_xet` + `hf_transfer` with automatic fallback, 45s stall & sustained `<15 MB/s` fail-fast `SlowDownloadAbort`, multi-endpoint probing, configurable fallback mirrors, disk-budgeted `AsyncModelPrefetcher`, and `prune_unused_hf_models`.
- **Zero-Touch Statistical Profiler & Hardware Telemetry Tickets (`velarun.profiler` / `vr-prof`)**:
  - Subprocess `sitecustomize.py` hook (`VR_AUTOPROF=1`, 4 Hz main-thread stack sampler, `<0.1%` overhead, zero CUDA sync) + automatic ingestion of sibling `*_gpu_telemetry_summary.json` flagging `GPU_UNDERUTILIZED` P1 optimization tickets and `[step-hb]` phase timelines.
- **Hardened Dual-Track Sync, Pipelines & Zero-Weight Preflight (`velarun.storage`, `velarun.pipeline`, `velarun.preflight`)**:
  - Git + S3/B2/Drive `DualTrackSync` (`vr-sync`) with stale `.git/index.lock` cleanup, pre-reset worktree salvage, `/tmp` shallow-clone emergency push, SHA-256 dedup, and `*.partial.jsonl` cross-machine handoff.
  - Declarative metric gates (`Gate`, `Versus`, `evaluate_gates`), `ResumableLog`, and seconds-fast `meta`-device model preflight (`vr-preflight`).

---

## Installation

Zero mandatory package dependencies (pure Python 3.10+ stdlib core):

```bash
pip install git+https://github.com/lxingrui/velarun.git
# or pin a release tag:
pip install git+https://github.com/lxingrui/velarun.git@v0.1.1
# optional S3/B2 support:
pip install "velarun[s3] @ git+https://github.com/lxingrui/velarun.git"
```

---

## Quick Start

### 1. Scaffold Launcher & Pipeline Templates

```bash
vr-init my-experiment --project my-experiment --git-repo https://github.com/you/my-experiment.git
```

### 2. Schedule Multi-GPU / Multi-Lane DAG Jobs with Live Batch Upshifting

```python
from velarun import (
    AdaptiveTaskPlugin,
    Job,
    Manifest,
    SchedOptions,
    Scheduler,
)

manifest = Manifest([
    Job(
        name="train_run1",
        vram_gb=22.0,
        host_ram_gb=12.0,
        cmd="python train.py --micro-bs 64 --grad-accum 1 --out ckpts/run1",
        out="ckpts/run1",
        done=["ckpts/run1/best/adapter_model.safetensors"],
    ),
    Job(
        name="eval_run1",
        vram_gb=14.0,
        cmd="python eval.py --eval-bs 8 --ckpt ckpts/run1/best --out results/run1.json",
        wait=["ckpts/run1/best/adapter_model.safetensors"],
        after=["train_run1"],
    ),
    Job(
        name="summarize",
        vram_gb=0.0,
        cmd="python report.py",
        cpu=True,
        after=["eval_run1"],
    ),
])

sched = Scheduler(plugin=AdaptiveTaskPlugin(scripts=("train.py",), eval_scripts=("eval.py",)))
res = sched.run(manifest, SchedOptions(enable_autoprof=True, enable_hot_eval_bs=True))
```

### 3. Pair with Celeris for Accelerated HF-Native Eval Workers

Inside any job scheduled by `VelaRun`, pass `EvalBatchClient` directly into `Celeris` so `VelaRun` drives live batch-size upshifting & OOM backoff while `Celeris` drives CUDA Graph + PagedRadix GPU execution:

```python
from velarun.worker import EvalBatchClient
from celeris import Celeris

ctl = EvalBatchClient(initial_batch_size=8)
with Celeris(model, tokenizer, batch_ctl=ctl) as engine:
    outputs = engine.generate(prompts, max_new_tokens=256)
```

## CLI Tools

| Command | Module | Purpose |
|---|---|---|
| `vr-par` | `velarun.scheduler.engine` | Multi-GPU / multi-lane DAG scheduler |
| `vr-prof` | `velarun.profiler.autoprof` | Summarize profiles, GPU telemetry & optimization tickets |
| `vr-sync` | `velarun.storage.sync` | Dual-track Git + S3/B2/Drive sync & partial handoff |
| `vr-pod` | `velarun.host.shutdown` | Reliable Vast.ai / RunPod / Colab auto-shutdown |
| `vr-watchdog` | `velarun.host.colab_watchdog` | Colab Pro+ supervised runner & runtime unassign |
| `vr-preflight` | `velarun.preflight.model` | Zero-weight HF model config & `meta`-device verification |
| `vr-init` | `velarun.cli` | Scaffold launcher scripts and starter pipeline |

## License

MIT License.
