# VelaRun

> **Zero-dependency single-node (single- & multi-GPU) cloud GPU orchestration, persistent resident execution, live dynamic batching, item-level resumable eval, zero-touch profiling, anti-bypass linting, dual-track sync, and auto-shutdown runtime for Vast.ai, RunPod, and Google Colab Pro+.**
>
> **Version**: `0.3.4` | **License**: MIT | **Companion Inference Engine**: [Celeris](https://github.com/lxingrui-kit/celeris) (`VelaRun` orchestrates any workload — SFT/RL training, vLLM, SGLang, or Celeris — with zero hard coupling)

---

## Core Capabilities

- **Multi-GPU & Multi-Lane Resource Scheduler (`velarun.scheduler` / `vr-par`)**:
  - **Pareto Beam-Search Vector Bin-Packing (`beam_width=128`)**: schedules across live zero-fork `ctypes` NVML/DXGI VRAM (per-SID attribution + Windows WDDM shared-memory spill guard), Host RAM (cgroup v1/v2 with reclaimable `inactive_file`), CPU core quota, HBM contention curve, `exclusive=1` cards, `group_caps`, and model co-residency affinity.
  - **Pure In-Memory JIT VRAM Tuning**: starts clean every run with live telemetry + thread-safe v2 IPC `hot_ctrl` upshifting and OOM bracket learning purely in memory (no cross-run profile pollution unless explicitly opted in via `--persist-vram-profile` / `--persist-perf-profile`).
  - **Live Dynamic Eval Batch Upshifting (`hot_ctrl` + `EvalBatchController`)**: headroom-scaled stabilization window (`18s–45s`), `8x/4x/2x/1.5x/1.25x` fast-jump + OOM bracket bisection, OLS empirical VRAM slope prediction, fixed-pool ceiling awareness (`hard_max_batch` / `fixed_pool`), demand-saturation gate, and sustained-headroom cooldown reprobe.
  - **Clean Console Telemetry & Single-Authority Heartbeat**: compact regular `[vr-par]` beats with mode-synced colors (`FULL` / `PIECEWISE` / `EAGER`), 10-beat timestamp/phase status cadence, ANSI-safe line wrapping, and exclusive `[step-hb]` ownership when paired with Celeris (`run_resumable_eval` owns global resumed+pending totals; `EvalBatchClient.report_progress` owns non-resumable runs).
  - **Resilience & Budget Guards**: `rc=85` graceful session deadline drain (`VR_SESSION_DEADLINE_TS`), `rc=86` FlashAttention eviction solo retry, `rc=88` NO-GO preemption, `rc=137` Host-RAM SIGKILL rung step-down, `EtaOverrunGuard`, and 2-tier disk warn/abort (`rc=3`).
- **Persistent Resident Chain Runner (`velarun.pipeline.resident` / `ResidentChainRunner`)**:
  - Runs multi-model / multi-suite evaluation chains inside a **single long-lived GPU worker process**: ~`0.0s` hot switching across consecutive same-model tasks (preserving live weights, tokenizer, `extras`, and compiled/fused engine state).
  - **Resume-Aware RAII Async Prefetch & `smallest_first` Ordering**: skips downloading models whose tasks are already finished on resume, overlaps next-model downloads/dataset prep with active GPU compute (`AsyncStagePrefetcher` / `AsyncAssetPool`), and supports `defer_next_model_until_loaded=True`.
  - **JIT-Deferred Host-RAM Double-Buffering**: optional `cpu_model_loader` preloads the next model into Host CPU RAM only *after* the active GPU model finishes Triton JIT / first-step warmup (`notify_resident_compute_active`), avoiding CPU/GIL contention during cold compilation.
  - **Deterministic Zero-Leak Teardown & Fault Isolation**: detaches GPU parameter/buffer storage on unload, clears Celeris/Accelerate/cuBLAS/cuFFT workspaces, recursively clears traceback frames on isolated task failures, and runs O(k) sort-first `_diagnose_cuda_leaks` (including `view._base` detection).
- **Default-On Item-Level Resumable Eval & Dynamic NO-GO Gates (`velarun.pipeline.eval_runner`, `velarun.worker`)**:
  - `run_resumable_eval` and one-stop `run_celeris_resumable_eval` wire `EvalBatchClient`, `Celeris`, coalesced `*.partial.jsonl` atomic append/fsync (`config_sig`-tagged), `PartialHeartbeatThread` background push, and `check_session_deadline` out of the box.
  - Dynamic per-arm early stopping via `ArmNoGoMonitor` & `DeltaPpGate` (`rc=88` scheduler IPC preemption), pure-Python `wilson_ci` / `exact_mcnemar_two_sided`, and `batched_gram_svdvals` / `batched_top_r_left_singular` (GPU Gram + CPU LAPACK `eigvalsh`/`eigh`, up to 16.5x faster than GPU cuSOLVER on small recurrent-state matrices, with `return_on_cpu=True`).
- **Zero-Touch Statistical Profiler & Live `[ALERT]` Detectors (`velarun.profiler` / `vr-prof`)**:
  - Subprocess `sitecustomize.py` hook (`VR_AUTOPROF=1`, 4 Hz main-thread stack sampler, `<0.1%` overhead, zero CUDA sync) with sliding-window live `[ALERT]` emission: `PYTHON_OVERHEAD`, `CUDA_HOST_SYNC`, `VRAM_MONOTONIC_LEAK`, and `GPU_UNDERUTILIZED`.
  - Attributes GPU small-matrix stalls to `cusolver_linalg`, tracks `[step-hb]` phase timelines, and emits machine-readable `perf_ticket.json` + Markdown summaries.
- **Canonical Colab Pro+ Launcher & Cloud Lifecycle (`velarun.host` / `vr-colab-cell`, `vr-colab-runner`, `vr-pod`, `vr-watchdog`)**:
  - `vr-colab-cell --scan-dir <proj>` AST-scans all unconditional third-party imports (including lazy function imports) and generates a slim, regression-proof Colab single-cell runner with: startup GPU orphan reaper, `start_new_session=True` + `os.killpg` clean Ctrl+C cleanup (keeping runtime alive on manual Stop), automatic `runtime.unassign()` on finish/error, pure-Python Drive API v3 zero-mount sync & `RUN_ID` auto-resume, safe Triton accel stack + `--only-binary=:all:` zero-compile tries, and `HF_TOKEN` injection.
  - Reliable Vast.ai / RunPod CLI + REST API `destroy`/`stop` auto-shutdown (`vr-pod`), `/tmp` warm state (`vr-warm-state`), and single-core CPU responsiveness benchmark (`cpu_single_core_bench`).
- **Strict Anti-Bypass AST Linter (`velarun.lint` / `vr-lint --strict`)**:
  - Static pre-push / CI gate blocking silent inference regressions and agent shortcuts (`BYPASS_CELERIS_GENERATE`, `UNJUSTIFIED_DOWNGRADE`, `LOCKED_EVAL_BS_ONE`, `SERIAL_SINGLE_ITEM_DECODE`, `RAW_AUTOREGRESSIVE_LOOP`, `STATIC_BATCH_LOOP`, `OOM_SWALLOWED_IN_EXCEPT`, `MISSING_BATCH_CTL_WIRE`, `MISSING_EVAL_BATCH_CLIENT`, `BYPASSED_VELARUN_SCHEDULER`, `DISCARDED_POLL_BATCH_RESULT`, `PREFILL_FULL_VOCAB_LOGITS`, `GPU_SMALL_BATCH_CUSOLVER`, `FRAGILE_CACHE_ATTR_ACCESS`, `UNCLOSED_CELERIS_ENGINE`, `MISSING_ITEM_RESUME`).
- **Fast Model Downloader, Dynamic FLA Preflight & Dual-Track Sync (`velarun.models`, `velarun.preflight`, `velarun.storage`)**:
  - `hf_xet` + `hf_transfer` with stall-guarded `SlowDownloadAbort`, disk-budgeted `AsyncModelPrefetcher`, and `prune_unused_hf_models`.
  - Zero-weight `meta`-device `vr-preflight` with dynamic 43-arch `fla` auto-registration and fast-kernel checks (avoiding false `causal-conv1d` warnings on token-shift architectures like RWKV-7).
  - Hardened Git + S3/B2/Drive `DualTrackSync` (`vr-sync`) with stale lock recovery, SHA-256 dedup, and `*.partial.jsonl` cross-machine handoff.

---

## Installation

Zero mandatory package dependencies (pure Python 3.10+ stdlib core):

```bash
pip install git+https://github.com/lxingrui-kit/velarun.git
# or pin the latest release tag:
pip install git+https://github.com/lxingrui-kit/velarun.git@v0.3.4
# optional extras:
pip install "velarun[s3] @ git+https://github.com/lxingrui-kit/velarun.git@v0.3.4"
pip install "velarun[preflight] @ git+https://github.com/lxingrui-kit/velarun.git@v0.3.4"
```

---

## Quick Start

### 1. One-Stop Item-Level Resumable Eval with Celeris

Eliminate boilerplate while automatically wiring `EvalBatchClient`, `Celeris`, `*.partial.jsonl` atomic resume, `PartialHeartbeatThread`, and session deadline checks:

```python
from velarun import run_celeris_resumable_eval

summary = run_celeris_resumable_eval(
    items,
    target_json_path="results/gsm8k_eval.json",
    model=model,
    tokenizer=tokenizer,
    prompt_fn=lambda item: item["prompt"],
    score_fn=lambda item, text: {"id": item["id"], "pred": text, "correct": grade(item, text)},
    config_sig="qwen35-9b-gsm8k-v1",
    phase="gsm8k",
    initial_batch_size=16,
    max_new_tokens=256,
    celeris_kwargs={"vram_utilization": "auto", "log_plan": True},
)
```

### 2. Multi-Model Persistent Resident Chain (Zero Cold-Start + Async Prefetch)

```python
from velarun import ResidentChainRunner, ResidentTaskSpec

runner = ResidentChainRunner(
    model_loader=load_model_and_tokenizer,
    order_policy="smallest_first",
    defer_next_model_until_loaded=True,
    host_ram_double_buffer=True,
    cpu_model_loader=load_model_to_cpu,
)
summary = runner.run([
    ResidentTaskSpec(
        name="suite_a",
        model_id="Qwen/Qwen3.5-9B",
        done_file="out/suite_a.json",
        run_fn=run_suite_a,
    ),
    ResidentTaskSpec(
        name="suite_b",
        model_id="Qwen/Qwen3.5-9B",  # ~0.0s hot switch, zero reload!
        done_file="out/suite_b.json",
        run_fn=run_suite_b,
    ),
    ResidentTaskSpec(
        name="suite_c",
        model_id="fla-hub/RWKV7-G1j-7.2B-20260831",  # prefetched while Qwen runs
        done_file="out/suite_c.json",
        run_fn=run_suite_c,
    ),
])
```

### 3. Schedule Multi-GPU / Multi-Lane DAG Jobs (`vr-par` / `Scheduler`)

```python
from velarun import AdaptiveTaskPlugin, Job, Manifest, SchedOptions, Scheduler

manifest = Manifest([
    Job(
        name="resident_eval",
        vram_gb=20.0,
        host_ram_gb=16.0,
        cmd="python run_eval.py --eval-bs 16 --out results/eval.json",
        out="results/eval.json",
        done=["results/eval.json"],
    ),
    Job(
        name="summarize",
        vram_gb=0.0,
        cmd="python report.py",
        cpu=True,
        after=["resident_eval"],
    ),
])

sched = Scheduler(plugin=AdaptiveTaskPlugin(eval_scripts=("run_eval.py",)))
res = sched.run(manifest, SchedOptions(enable_autoprof=True, enable_hot_eval_bs=True))
```

### 4. Pre-Push Linting, Zero-Weight Preflight & Colab Cell Generation

```bash
# 1. Enforce zero-bypass & anti-bug static gate (P0/P1):
python -m velarun.lint ./my_project --strict

# 2. Zero-weight config & fast-kernel preflight (supports HF + 43 FLA linear/hybrid archs):
vr-preflight Qwen/Qwen3.5-9B fla-hub/RWKV7-G1j-7.2B-20260831 tiiuae/Falcon-H1-7B-Instruct

# 3. Generate canonical Colab Pro+ single-cell runner with AST-discovered dependencies:
python -m velarun.host.colab_cell \
  --project MyProject \
  --bundle-name MyProject_latest.tar.gz \
  --entry MyProject/run_eval.py \
  --model-id Qwen/Qwen3.5-9B \
  --suites suite_a,suite_b \
  --scan-dir ./MyProject
```

---

## CLI Tools

| Command | Module | Purpose |
|---|---|---|
| `vr-par` | `velarun.scheduler.engine` | Multi-GPU / multi-lane DAG scheduler with live `hot_ctrl` batch upshifting |
| `vr-lint` | `velarun.lint` | Strict AST linter enforcing Celeris + VelaRun zero-bypass & anti-bug rules |
| `vr-colab-cell` | `velarun.host.colab_cell` | Generate canonical Colab Pro+ single-cell runner with AST import scanning |
| `vr-colab-runner` | `velarun.host.colab_runner` | Slim Colab execution runtime (Drive API v3 sync, resume, orphan reap, unassign) |
| `vr-preflight` | `velarun.preflight.model` | Zero-weight HF/FLA model config, `meta`-device & fast-kernel preflight |
| `vr-prof` | `velarun.profiler.autoprof` | Summarize AutoProf traces, GPU telemetry, live alerts & optimization tickets |
| `vr-sync` | `velarun.storage.sync` | Dual-track Git + S3/B2/Drive sync & `*.partial.jsonl` cross-machine handoff |
| `vr-uploader` | `velarun.storage.uploader` | Background artifact uploader worker |
| `vr-ready` | `velarun.storage.ready` | Ready-marker registry inspection & waiting |
| `vr-pod` | `velarun.host.shutdown` | Reliable Vast.ai / RunPod / Colab auto-shutdown |
| `vr-watchdog` | `velarun.host.colab_watchdog` | Colab Pro+ supervised runner & runtime unassign |
| `vr-reap` | `velarun.host.reap` | Orphan GPU worker process cleanup |
| `vr-gpu-profile` | `velarun.host.gpu_profile` | Hardware GPU/CPU capability & single-core responsiveness probe |
| `vr-warm-state` | `velarun.host.warm_state` | Ephemeral `/tmp` warm state across container restarts |
| `vr-perf` | `velarun.scheduler.perf` | Inspect / manage optional persisted VRAM & throughput profiles |
| `vr-notify` | `velarun.notify.feishu` | Feishu webhook run completion & alert notifications |
| `vr-init` | `velarun.cli` | Scaffold launcher scripts and starter pipeline |

## License

MIT License.
