"""Centralized configuration, constants, patterns, and data models for `velarun.lint`."""
from __future__ import annotations

from dataclasses import dataclass
import re

LINT_CONFIG: dict[str, object] = {
    "file_pragma_head_lines": 20,
    "small_bs_cap_upper": 64,
    "max_cpu_cache_mb": 8192,
    "vram_tier_min_gb": 8.0,
    "vram_tier_max_gb": 128.0,
}

_ALLOW_CELERIS_RE = re.compile(r"#\s*(?:celeris|velarun|vr-lint)-allow\s*:\s*(\S.+)")
_ALLOW_FILE_RE = re.compile(r"#\s*(?:celeris|velarun|vr-lint)-allow-file(?:\[([A-Za-z0-9_,\s-]+)\])?\s*:\s*(\S.+)")
_ALLOW_NO_RESUME_RE = re.compile(r"#\s*user-approved-no-resume\s*:\s*(\S.+)")

_MODEL_OBJ_NAMES = frozenset({
    "model", "llm", "vlm", "base_model", "hf_model", "causal_lm", "net", "m",
    "backbone", "qwen", "lm", "policy_model", "ref_model", "audio_lm", "speech_lm",
})
_NON_LLM_SCORER_OWNERS = frozenset({
    "whisper", "whisper_model", "asr", "asr_model", "stt", "transcriber",
    "wavlm", "ecapa", "codec", "vocoder", "wavtokenizer",
})
_NON_DECODE_RUN_OWNERS = frozenset({
    "subprocess", "os", "asyncio", "pytest", "sched", "scheduler",
    "runner", "pipe", "pipeline", "re", "threading", "pool", "loop", "cli",
})
_EVAL_FILENAME_TOKENS = ("eval", "bench", "probe", "infer", "run_", "stage_a", "stage_b", "runner", "arena")
_GPU_HELPER_FILENAME_RE = re.compile(
    r"(?:^resident_worker\.py$|^common_.*\.py$|.*_interventions\.py$)",
    re.IGNORECASE,
)
_CUSOLVER_LINALG_FUNCS = frozenset({"svd", "svdvals", "eigh", "eigvalsh"})
_LAUNCHER_FILENAME_RE = re.compile(
    r"(?:^colab_run\.py$|^run_.*\.py$|^launch.*\.py$|_launcher\.py$|_pod\.py$)",
    re.IGNORECASE,
)
_WORKER_TARGET_RE = re.compile(
    r"(?:stage_[ab]\b|_bench\.py\b|_eval\.py\b|_runner\b|stage_a_runner\b|\.stage_[ab]\b|probe_[a-z0-9_]+\.py\b|\bprobe_[a-z0-9_]+\b)",
    re.IGNORECASE,
)
_SHELL_DIRECT_WORKER_RE = re.compile(
    r"\bpython(?:3(?:\.\d+)?)?\b[^\n]*(?:-m\s+[A-Za-z0-9_.]*(?:stage_[ab]|eval|bench|runner|probe)\b|[A-Za-z0-9_/.-]*(?:_bench|_eval|stage_[ab]|_runner|probe_[a-z0-9_]+)\.py\b)",
    re.IGNORECASE,
)
_SCHED_MARKERS = ("velarun.scheduler", "vr-par", "Scheduler(", "run_batch(", "EvalBatchPlugin")
_SCHED_AST_SYMBOLS = frozenset({"Scheduler", "run_batch", "EvalBatchPlugin"})
_RESUME_AST_SYMBOLS = frozenset({
    "run_resumable_eval",
    "run_celeris_resumable_eval",
    "load_partial_records",
    "append_partial_records",
    "PartialAppendSession",
    "ResumableLog",
    "partial_path_for",
})
_INFER_AST_SYMBOLS = frozenset({
    "Celeris",
    "InferenceEngine",
    "ContinuousBatchDecoder",
    "AutoModelForCausalLM",
    "from_pretrained",
    "run_celeris_resumable_eval",
})
_SPOOF_ENV_KEYS = frozenset({
    "VR_EVAL_BS_CTRL",
    "VR_EVAL_BS_ACK",
    "VR_SCHED_PID",
    "VR_SCHED_TOKEN",
    "VR_SCHED_HANDSHAKE",
})
_FORBIDDEN_GUARD_SYMBOLS = (
    "allow_reference_generate",
    "_is_active_cuda_process",
    "_celeris_strict_guarded",
    "_celeris_orig_generate",
    "install_strict_guards",
)
_BENIGN_TRY_OWNERS = frozenset({
    "os", "sys", "path", "pathlib", "shutil", "json", "time", "re", "math",
    "logging", "warnings", "gc", "importlib", "subprocess", "tempfile", "glob",
    "hashlib", "base64", "urllib", "requests", "socket", "threading", "atexit",
})
_BENIGN_TRY_CALLS = frozenset({
    "open", "print", "int", "float", "str", "bool", "len", "dict", "list", "set",
    "tuple", "getattr", "setattr", "delattr", "hasattr", "isinstance", "issubclass",
    "next", "iter", "min", "max", "sum", "sorted", "enumerate", "zip", "range",
    "Path", "remove", "unlink", "rmdir", "makedirs", "mkdir", "stat", "getsize",
    "exists", "isfile", "isdir", "loads", "load", "dumps", "dump", "close",
    "flush", "read_text", "write_text", "read_bytes", "write_bytes", "replace",
    "rmtree", "copy", "copy2", "copyfile", "collect", "sleep", "kill", "killpg",
    "find_spec", "import_module", "distribution",
})
_SKIP_DIRS = frozenset({
    ".git", ".venv", "venv", "__pycache__", "build", "dist", "node_modules", ".pytest_cache",
})

_METHOD_CYCLE_ATTR_PREFIXES = (
    "update_",
    "forward",
    "step",
    "decode",
    "prefill",
    "apply_",
    "crop",
    "reorder",
    "get_",
    "set_",
    "reset",
)
_METHOD_CYCLE_ATTR_SUFFIXES = (
    "_forward",
    "_state",
    "_step",
    "_fn",
    "_update",
)
_CPU_CACHE_BUDGET_TOKENS = frozenset({
    "max_cpu_mb",
    "max_bytes",
    "max_cache_bytes",
    "max_entries",
    "max_items",
    "max_gb",
    "max_mb",
    "nbytes",
    "element_size",
    "evict",
    "popitem",
    "OrderedDict",
    "lru_cache",
    "maxsize",
    "_evict",
    "ByteBudgetCache",
    "ManagedLRUCache",
    "create_cache",
    "ResourceScope",
    "resource_scope",
})
_DUPLICATED_MODEL_CFG_ATTRS = frozenset({
    "mamba_n_heads",
    "mamba_num_heads",
    "mamba_d_head",
    "mamba_head_dim",
    "mamba_d_state",
    "ssm_state_size",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
})
_CLEANUP_METHOD_NAMES = frozenset({
    "close", "unlink", "remove", "rmtree", "flush", "sync", "join", "cancel",
    "terminate", "kill", "killpg", "release", "clear", "pop", "discard", "empty_cache",
})
_VRAM_TIER_NAMES = frozenset({
    "tot_vram_gib",
    "tot_vram_gb",
    "total_vram_gib",
    "total_vram_gb",
    "gpu_vram_gb",
    "gpu_vram_gib",
    "gpu_mem_gb",
    "gpu_mem_gib",
    "vram_total_gb",
    "vram_total_gib",
    "total_memory",
})

# A-Class Zero-Exception Invariants: NEVER honor `# celeris-allow:` / `# vr-lint-allow:` pragmas!
A_CLASS_ZERO_EXCEPTION_RULES = frozenset({
    "RAW_AUTOREGRESSIVE_LOOP",
    "BYPASSED_VELARUN_SCHEDULER",
    "LOCKED_EVAL_BS_ONE",
    "HARDCODED_BS_CAP",
    "HARDCODED_VRAM_TIER",
    "BYPASS_STRICT_GUARD",
})

_HIGH_RISK_BYPASS_RE = re.compile(
    r"\b("
    r"generate|perf_mode|eager|piecewise|paged|use_paged_cache|batch_size|eval_bs|"
    r"chunk_size|vram|cuda|celeris|evalbatch|scheduler|override|prefill_fn|"
    r"prefill_batch_fn|step_hook|backend|hook|attention|attn|forbid_math_sdpa|"
    r"token_budget|radix|speculative|parity|forward_decode|logits_to_keep|"
    r"apply_chat_template|enable_thinking|past_key_values|cache_params|"
    r"resident_group|no_resume|skip_resume|model\s*\("
    r")\b",
    re.IGNORECASE,
)
_LOW_RISK_PRAGMA_RE = re.compile(
    r"\b("
    r"cpu[\s_-]*only|byte[\s_-]*capped|lru|restores?\s+pre[\s_-]*existing|"
    r"nltk|tokenizer|json|dataset|split\s+probe|sandboxed|checker|csv|yaml|"
    r"regex|cpu\s+fallback|autoprocessor|cache\s+read|non[\s_-]*fatal|cleanup"
    r")\b",
    re.IGNORECASE,
)
_LOW_RISK_STMT_RE = re.compile(r"^\s*(?:except\b|finally\s*:|setattr\s*\(|delattr\s*\()")

_UNSET = object()


@dataclass(frozen=True)
class LintFinding:
    path: str
    lineno: int
    priority: str  # "P0" | "P1"
    code: str
    message: str


@dataclass(frozen=True)
class BypassAuditEntry:
    """One glass-box audited pragma or explicit `EngineOverride(...)` surfaced directly to console."""

    path: str
    lineno: int
    kind: str  # "pragma_inline" | "pragma_file" | "pragma_no_resume" | "engine_override"
    detail: str
    snippet: str = ""
    risk: str = "high"  # "high" | "low"
