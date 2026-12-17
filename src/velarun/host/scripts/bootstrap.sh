#!/usr/bin/env bash
# Generic idempotent cloud bootstrap script (v2):
#   1) Detect Colab / Vast.ai / RunPod, load /etc/environment on Vast, verify persistent store
#   2) Check ephemeral warm state (skip redundant pip install on same live container)
#   3) Two-phase restore (small metadata sync first, large artifacts in background)
#   4) Verify shutdown tooling (runpodctl on RunPod / vastai on Vast.ai) & print GPU/CPU profile
set -euo pipefail

# Vast.ai non-login shells may omit container env vars stored in /etc/environment.
load_etc_env_missing() {
  [ -f /etc/environment ] || return 0
  local line k v
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line#export }"
    case "$line" in
      ''|\#*) continue ;;
      *=*) ;;
      *) continue ;;
    esac
    k="${line%%=*}"
    v="${line#*=}"
    case "$k" in
      PATH|HOME|PWD|SHELL|USER|TERM|SHLVL|_) continue ;;
    esac
    [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [ -n "${!k:-}" ] && continue
    v="${v#\"}"; v="${v%\"}"
    v="${v#\'}"; v="${v%\'}"
    export "$k=$v"
  done < /etc/environment
}
load_etc_env_missing

IS_COLAB=0
IS_VAST=0
if [ "${VR_PLATFORM:-}" = "colab" ] || [ -n "${COLAB_RELEASE_TAG:-}" ] || [ -d /var/colab ]; then
  IS_COLAB=1
  export VR_PLATFORM=colab
elif [ "${VR_PLATFORM:-}" = "vast" ] || [ -n "${VAST_CONTAINERLABEL:-}" ] || [ -n "${VAST_INSTANCE_ID:-}" ] || [ -n "${VAST_TCP_PORT_22:-}" ]; then
  IS_VAST=1
  export VR_PLATFORM=vast
fi

if [ "$IS_COLAB" = 1 ]; then
  WORKDIR="${VR_WORKDIR:-/content}"
  if [ -z "${VR_STORE_DIR:-}" ] && [ -d /content/drive/MyDrive ]; then
    export VR_STORE_DIR="/content/drive/MyDrive/${VR_PROJECT_NAME:-velarun}-store"
  fi
  [ -n "${VR_STORE_DIR:-}" ] && mkdir -p "$VR_STORE_DIR"
else
  WORKDIR="${VR_WORKDIR:-/workspace}"
fi

STATE_DIR="${VR_STATE_DIR:-logs/runner}"
mkdir -p "$STATE_DIR"

REQ_FP=""
if [ -f "requirements.txt" ]; then
  REQ_FP="$(sha256sum requirements.txt 2>/dev/null | awk '{print $1}' || true)"
fi

WARM_BOOT="0"
if [ "${VR_WARM_STATE:-1}" != "0" ] && command -v vr-warm-state >/dev/null 2>&1; then
  WARM_BOOT="$(vr-warm-state --print-boot-flag --fingerprint "$REQ_FP" 2>/dev/null || echo 0)"
fi

if [ "$WARM_BOOT" = "1" ]; then
  _BOOT_DEP="warm(fp=${REQ_FP:0:8})"
elif [ -f "requirements.txt" ]; then
  _BOOT_DEP="pip(requirements.txt)"
  _PY_BIN="$(command -v python3 2>/dev/null || command -v python)"
  _PIP_EXTRA=()
  if "$_PY_BIN" -m pip install --help 2>/dev/null | grep -q -- '--break-system-packages'; then
    _PIP_EXTRA+=(--break-system-packages)
  fi
  _TORCH_BEFORE="$("$_PY_BIN" -c 'import torch; print(f"{torch.__version__}|{torch.version.cuda}")' 2>/dev/null || echo '')"
  if command -v uv >/dev/null 2>&1 || "$_PY_BIN" -m pip install -q --no-input --disable-pip-version-check "${_PIP_EXTRA[@]+"${_PIP_EXTRA[@]}"}" uv >/dev/null 2>&1; then
    uv pip uninstall --python "$_PY_BIN" "${_PIP_EXTRA[@]+"${_PIP_EXTRA[@]}"}" -q torchao >/dev/null 2>&1 || true
    if ! timeout "${VR_PIP_TIMEOUT_MIN:-20}m" uv pip install --python "$_PY_BIN" "${_PIP_EXTRA[@]+"${_PIP_EXTRA[@]}"}" -q -r requirements.txt; then
      timeout "${VR_PIP_TIMEOUT_MIN:-20}m" "$_PY_BIN" -m pip install -q "${_PIP_EXTRA[@]+"${_PIP_EXTRA[@]}"}" -r requirements.txt \
        --no-input --disable-pip-version-check --timeout 60 --retries 3 || true
    fi
  else
    timeout "${VR_PIP_TIMEOUT_MIN:-20}m" "$_PY_BIN" -m pip install -q "${_PIP_EXTRA[@]+"${_PIP_EXTRA[@]}"}" -r requirements.txt \
      --no-input --disable-pip-version-check --timeout 60 --retries 3 || true
  fi
  # Guard against accidentally overwriting a CUDA torch build with CPU-only torch
  if [ -n "$_TORCH_BEFORE" ]; then
    VR_TORCH_BEFORE="$_TORCH_BEFORE" "$_PY_BIN" - <<'PY' || true
import os, sys
before = os.environ.get("VR_TORCH_BEFORE", "")
try:
    import torch
    after = f"{torch.__version__}|{torch.version.cuda}"
    if "|None" not in before and torch.version.cuda is None:
        print(f"[bootstrap][ERROR] CUDA torch ({before}) was overwritten by CPU torch ({after})!", file=sys.stderr)
        sys.exit(1)
except Exception as exc:
    print(f"[bootstrap][WARN] torch post-install check error: {exc}", file=sys.stderr)
PY
  fi
  if command -v vr-warm-state >/dev/null 2>&1; then
    vr-warm-state --mark-boot --fingerprint "$REQ_FP" || true
  fi
else
  _BOOT_DEP="none"
fi

if [ "${VR_RESTORE:-1}" != "1" ]; then
  rm -f "$STATE_DIR/.ready_scan.json" "$STATE_DIR/.restore_done.json" \
        "$STATE_DIR/.restore.pid" "$STATE_DIR/.restore_phase1.json"
  _BOOT_RESTORE="off"
elif [ -z "${VR_STORE_DIR:-}" ] && [ -z "${B2_BUCKET:-}" ]; then
  rm -f "$STATE_DIR/.ready_scan.json" "$STATE_DIR/.restore_done.json" \
        "$STATE_DIR/.restore.pid" "$STATE_DIR/.restore_phase1.json"
  vr-ready scan >/dev/null 2>&1 || true
  _BOOT_RESTORE="local-only"
else
  if [ -n "${VR_RCLONE_REMOTE:-}" ] && [ -n "${VR_STORE_DIR:-}" ] \
     && command -v rclone >/dev/null 2>&1; then
    rclone copy "$VR_RCLONE_REMOTE" "$VR_STORE_DIR" --transfers 8 --fast-list || true
  fi
  _RESTORE_OUT="$(timeout "${VR_RESTORE_META_TIMEOUT_MIN:-5}m" vr-sync restore \
    --max-size-kb 256 --marker "$STATE_DIR/.restore_phase1.json" 2>&1 | tail -n 1 || echo 'warn')"
  rm -f "$STATE_DIR/.ready_scan.json" "$STATE_DIR/.restore_done.json"
  nohup sh -c "vr-sync restore --marker $STATE_DIR/.restore_done.json; vr-ready scan" \
    >> "$STATE_DIR/restore.log" 2>&1 &
  _BG_PID=$!
  echo "$_BG_PID" > "$STATE_DIR/.restore.pid"
  _BOOT_RESTORE="${_RESTORE_OUT} (bg pid=${_BG_PID})"
fi

if [ "$IS_VAST" = 1 ]; then
  :
elif [ "$IS_COLAB" != 1 ] && ! command -v runpodctl >/dev/null 2>&1; then
  curl -fsSL -o /usr/local/bin/runpodctl \
    https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-linux-amd64 \
    && chmod +x /usr/local/bin/runpodctl || true
fi

echo "[bootstrap] deps=${_BOOT_DEP} | restore=${_BOOT_RESTORE}"
vr-gpu-profile
