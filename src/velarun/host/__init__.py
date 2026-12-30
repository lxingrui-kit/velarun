"""Host detection, hardware profiling, warm state, cloud shutdown, and orphan reaper."""

from velarun.host import colab_watchdog, gpu_lock, live_status
from velarun.host.colab_watchdog import call_colab_runtime_unassign
from velarun.host.gpu_lock import (
    GPUExclusiveLock,
    GPUExclusiveLockTimeoutError,
    GPUPreemptedError,
    acquire_gpu_lock,
    check_gpu_preempt_request,
    clear_gpu_preempt_request,
    gpu_exclusive_lock,
    gpu_lock_key,
    release_gpu_lock,
    request_gpu_preempt,
    try_acquire_gpu_lock,
)
from velarun.host.detector import (
    IS_COLAB,
    IS_LOCAL,
    IS_VAST,
    is_colab,
    is_local,
    is_vast,
    pick_hf_home,
    platform_name,
    refuse_local,
    vast_instance_id,
)
from velarun.host.gpu_profile import (
    DEFAULT_SCALE_VRAM,
    cpu_count,
    cpu_single_core_bench,
    cpu_single_core_info,
    default_vram,
    gpu_info,
    model_scale,
    plan,
    probe,
    ram_gb,
)
from velarun.host.live_status import (
    LiveStatusRenderer,
    collect_running_jobs,
    gpu_summary,
    read_active_pool,
    tail_lines,
)
from velarun.host.reap import reap, scan
from velarun.host.shutdown import (
    stop_cmds,
    stop_pod,
    vast_action,
    vast_api_key,
    vast_stop_cmds,
)
from velarun.host.warm_state import (
    clear_warm_state,
    is_bootstrap_warm,
    load_warm_state,
    mark_bootstrap_warm,
    norm_gpu_name,
    probe_shell_exports,
    record_eval_bs_state,
    record_profiles,
    record_resolved_model,
    record_vram_peak,
    update_warm_state,
)

__all__ = [
    "DEFAULT_SCALE_VRAM",
    "GPUExclusiveLock",
    "GPUExclusiveLockTimeoutError",
    "GPUPreemptedError",
    "IS_COLAB",
    "IS_LOCAL",
    "IS_VAST",
    "LiveStatusRenderer",
    "acquire_gpu_lock",
    "call_colab_runtime_unassign",
    "check_gpu_preempt_request",
    "clear_gpu_preempt_request",
    "clear_warm_state",
    "colab_cell",
    "colab_runner",
    "colab_watchdog",
    "collect_running_jobs",
    "cpu_count",
    "cpu_single_core_bench",
    "cpu_single_core_info",
    "default_vram",
    "gpu_exclusive_lock",
    "gpu_info",
    "gpu_lock",
    "gpu_lock_key",
    "gpu_summary",
    "is_bootstrap_warm",
    "is_colab",
    "is_local",
    "is_vast",
    "live_status",
    "load_warm_state",
    "mark_bootstrap_warm",
    "model_scale",
    "norm_gpu_name",
    "pick_hf_home",
    "plan",
    "platform_name",
    "probe",
    "probe_shell_exports",
    "ram_gb",
    "read_active_pool",
    "read_rclone_drive_oauth",
    "reap",
    "record_eval_bs_state",
    "record_profiles",
    "record_resolved_model",
    "record_vram_peak",
    "refuse_local",
    "release_gpu_lock",
    "request_gpu_preempt",
    "render_colab_cell",
    "run_colab_launcher",
    "scan",
    "stop_cmds",
    "stop_pod",
    "tail_lines",
    "try_acquire_gpu_lock",
    "update_warm_state",
    "vast_action",
    "vast_api_key",
    "vast_instance_id",
    "vast_stop_cmds",
]


def __getattr__(name: str):
    if name in ("colab_cell", "read_rclone_drive_oauth", "render_colab_cell"):
        import importlib

        _mod = importlib.import_module(f"{__name__}.colab_cell")
        return _mod if name == "colab_cell" else getattr(_mod, name)
    if name in ("colab_runner", "run_colab_launcher"):
        import importlib

        _mod = importlib.import_module(f"{__name__}.colab_runner")
        return _mod if name == "colab_runner" else getattr(_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
