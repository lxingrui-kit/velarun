#!/usr/bin/env bash
# Generic velarun v2 launch wrapper (RunPod / Vast.ai / Google Colab Pro+):
#   reap orphans -> tmux -> bootstrap -> run task entrypoint -> dual-track/partial sync -> notify -> stop_pod
set -euo pipefail
# Clear any leaked upstream ANSI color (e.g. git pull diffstat `\x1b[m` on Colab)
printf '\033[0m' || true

# Vast.ai non-login shells may omit container env vars stored in /etc/environment.
# Only hydrate variables that are NOT already set by the caller.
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

ENTRY="${VR_ENTRY:-pipeline.py}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

DRY=0
NO_TMUX=0
SKIP_BOOT="${VR_SKIP_BOOTSTRAP:-0}"
KEEP_POD="${VR_KEEP_POD:-0}"
SYNC="${VR_RUN_SYNC:-1}"
FRESH="${VR_FRESH:-0}"
PATCH_TAG="${VR_PATCH_TAG:-}"
PATCH_NOTE="${VR_PATCH_NOTE:-}"
PASS=()

usage() {
  cat <<'EOF'
Usage: bash run.sh [options] [<entry_args>...]

  --entry <script>    Python or shell task entrypoint (default VR_ENTRY or pipeline.py)
  --branch <name>     Target git branch for preflight & push (sets VR_GIT_BRANCH)
  --tag <label>       Create and push an annotated git tag during finalize
  --no-tmux           Run in current terminal without creating a tmux session
  --skip-bootstrap    Skip bootstrap phase
  --keep-pod          Do not stop/destroy the instance on exit
  --no-sync           Skip final git & large-store sync
  --dry-run           Pass --dry-run to entry; skip tmux, bootstrap, sync, and shutdown
  --fresh             Fresh run: skip restore and set VR_FRESH=1
  -h, --help          Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --entry) ENTRY="${2:?--entry requires a script path}"; shift 2 ;;
    --entry=*) ENTRY="${1#*=}"; shift ;;
    --branch) VR_GIT_BRANCH="${2:?--branch requires a branch name}"; export VR_GIT_BRANCH; shift 2 ;;
    --branch=*) VR_GIT_BRANCH="${1#*=}"; export VR_GIT_BRANCH; shift ;;
    --tag) PATCH_TAG="${2:?--tag requires a label}"; shift 2 ;;
    --tag=*) PATCH_TAG="${1#*=}"; shift ;;
    --note|--patch-note) PATCH_NOTE="${2:?}"; shift 2 ;;
    --note=*|--patch-note=*) PATCH_NOTE="${1#*=}"; shift ;;
    --no-tmux) NO_TMUX=1; shift ;;
    --skip-bootstrap) SKIP_BOOT=1; shift ;;
    --keep-pod) KEEP_POD=1; shift ;;
    --no-sync) SYNC=0; shift ;;
    --fresh) FRESH=1; PASS+=(--fresh); shift ;;
    --dry-run) DRY=1; PASS+=(--dry-run); shift ;;
    -h|--help) usage; exit 0 ;;
    *) PASS+=("$1"); shift ;;
  esac
done

[ -n "$PATCH_TAG" ] && export VR_PATCH_TAG="$PATCH_TAG"
[ -n "$PATCH_NOTE" ] && export VR_PATCH_NOTE="$PATCH_NOTE"

LOCAL="${VR_RUN_LOCAL:-0}"
case "$(uname -s 2>/dev/null || echo unknown)" in
  MINGW*|MSYS*|CYGWIN*) LOCAL=1 ;;
esac

IS_COLAB=0
IS_VAST=0
if [ "${VR_PLATFORM:-}" = "colab" ] || [ -n "${COLAB_RELEASE_TAG:-}" ] || [ -d /var/colab ]; then
  IS_COLAB=1
  export IS_COLAB=1 VR_PLATFORM=colab
elif [ "${VR_PLATFORM:-}" = "vast" ] || [ -n "${VAST_CONTAINERLABEL:-}" ] || [ -n "${VAST_INSTANCE_ID:-}" ] || [ -n "${VAST_TCP_PORT_22:-}" ]; then
  IS_VAST=1
  export IS_VAST=1 VR_PLATFORM=vast
fi

if [ "$IS_COLAB" = 1 ]; then
  if [ -z "${VR_STORE_DIR:-}" ] && [ -d /content/drive/MyDrive ]; then
    export VR_STORE_DIR="/content/drive/MyDrive/${VR_PROJECT_NAME:-velarun}-store"
  fi
  if [ "${VR_FORCE_TMUX:-0}" != 1 ]; then
    NO_TMUX=1
  fi
  export VR_MAX_HOURS="${VR_MAX_HOURS:-21.5}"
fi

if [ "$FRESH" = 1 ]; then
  export VR_FRESH=1 VR_RESTORE=0
fi

if [ "$DRY" = 0 ] && [ "$LOCAL" != 1 ]; then
  vr-sync git-preflight || echo "[warn] git preflight failed (continuing)"
fi

NS="${VR_NAMESPACE:-default}"

START_TS="$(date +%s)"
RUN_ID="${VR_RUN_ID:-$NS-$(date -u +%Y%m%d-%H%M%S)}"
export VR_RUN_ID="$RUN_ID" VR_RUN_START_TS="$START_TS" VR_NAMESPACE="$NS"

if [ -n "${VR_MAX_HOURS:-}" ] && [ -z "${VR_SESSION_DEADLINE_TS:-}" ]; then
  VR_SESSION_DEADLINE_TS="$(python3 -c "print(int(${START_TS} + float('${VR_MAX_HOURS}')*3600))")"
  export VR_SESSION_DEADLINE_TS
fi

if [ "$LOCAL" != 1 ]; then
  export VR_UPLOADER="${VR_UPLOADER:-1}" VR_UPLOAD_WORKERS="${VR_UPLOAD_WORKERS:-4}"
fi

SESSION="${VR_TMUX_SESSION:-cr-${NS//./-}}"
NOTIFY_ENV="/tmp/.vr_notify_env.$$"
LOG_DIR="${VR_STATE_DIR:-logs/runner}"

write_notify_env() {
  ( umask 077
    : > "$NOTIFY_ENV"
    for v in FEISHU_WEBHOOK FEISHU_SECRET GITHUB_TOKEN HF_TOKEN COLAB_RELEASE_TAG \
             TBE_RUNTIME_ADDR RUNPOD_POD_ID RUNPOD_API_KEY \
             VAST_API_KEY CONTAINER_ID VAST_CONTAINERLABEL VAST_INSTANCE_ID \
             AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY \
             AWS_ENDPOINT_URL AWS_DEFAULT_REGION B2_BUCKET; do
      val="${!v:-}"
      [ -n "$val" ] && printf 'export %s=%q\n' "$v" "$val" >> "$NOTIFY_ENV"
    done
    local extra
    for extra in $(compgen -e 2>/dev/null | grep -E '^(B2_|VR_|VAST_)' || true); do
      printf 'export %s=%q\n' "$extra" "${!extra}" >> "$NOTIFY_ENV"
    done
  )
}

reap_preflight() {
  local rc=0
  vr-reap --workdir "$ROOT" || rc=$?
  case "$rc" in
    0|3) ;;
    2) rm -f "$NOTIFY_ENV"; echo "[$NS] Active run detected (reap rc=2)" >&2; exit 1 ;;
    *) rm -f "$NOTIFY_ENV"; echo "[$NS] Orphan cleanup failed (reap rc=$rc); use VR_NO_REAP=1 to skip" >&2; exit 1 ;;
  esac
}

stop_pod() {
  vr-pod || log "[warn] auto-shutdown failed; instance left to platform timeout"
}

notify() { vr-notify "$@" >/dev/null 2>&1 || true; }

tmux_ui() {
  tmux set -g mouse on 2>/dev/null || true
  tmux set -g set-clipboard on 2>/dev/null || true
  tmux set -as terminal-features '*:clipboard' 2>/dev/null || true
}

log() { printf '[%s] %s %s\n' "$NS" "$(date -u +%H:%M:%S)" "$*"; }

UPLOADER_PID=""
PARTIAL_HB_PID=""
_FINALIZED=0

_is_pid_alive() {
  local p="$1"
  [ -n "$p" ] && kill -0 "$p" 2>/dev/null || return 1
  if [ -r "/proc/$p/stat" ]; then
    local st
    st="$(awk '{print $3}' "/proc/$p/stat" 2>/dev/null || true)"
    [ "$st" = "Z" ] && return 1
  fi
  return 0
}

_wait_pid_timeout() {
  local pid="$1" max="$2" py
  py="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
  if [ -n "$py" ]; then
    "$py" - "$pid" "$max" <<'PY' >/dev/null 2>&1 &
import os, signal, sys, time
pid = int(sys.argv[1]); limit = max(1.0, float(sys.argv[2]))
deadline = time.monotonic() + limit
def alive(p):
    try:
        os.kill(p, 0)
    except OSError:
        return False
    try:
        with open(f"/proc/{p}/stat", "r", encoding="utf-8", errors="ignore") as f:
            parts = f.read().rsplit(")", 1)[-1].split()
            if parts and parts[0] == "Z":
                return False
    except OSError:
        pass
    return True
def descendants(root_pid):
    children = {}
    try:
        for ent in os.listdir("/proc"):
            if not ent.isdigit():
                continue
            try:
                with open(f"/proc/{ent}/stat", "r", encoding="utf-8", errors="ignore") as f:
                    ppid = int(f.read().rsplit(")", 1)[-1].split()[1])
                children.setdefault(ppid, []).append(int(ent))
            except (OSError, IndexError, ValueError):
                pass
    except OSError:
        return []
    out, stack = [], [root_pid]
    while stack:
        cur = stack.pop()
        for ch in children.get(cur, ()):
            out.append(ch); stack.append(ch)
    return out
while time.monotonic() < deadline:
    if not alive(pid):
        sys.exit(0)
    time.sleep(1.0)
if not alive(pid):
    sys.exit(0)
targets = descendants(pid) + [pid]
for p in targets:
    try: os.kill(p, signal.SIGTERM)
    except OSError: pass
kill_at = time.monotonic() + 10.0
while time.monotonic() < kill_at:
    if not alive(pid):
        sys.exit(0)
    time.sleep(0.5)
for p in descendants(pid) + [pid]:
    try: os.kill(p, signal.SIGKILL)
    except OSError: pass
PY
    local wd=$! rc=0
    wait "$pid" 2>/dev/null || rc=$?
    kill -KILL "$wd" 2>/dev/null || true
    wait "$wd" 2>/dev/null || true
    return "$rc"
  fi
  local rc=0
  wait "$pid" 2>/dev/null || rc=$?
  return "$rc"
}

start_uploader() {
  [ "$DRY" = 1 ] && return 0
  [ "$LOCAL" = 1 ] && return 0
  [ "${VR_UPLOADER:-0}" = "1" ] || return 0
  vr-uploader --run-id "$RUN_ID" --group "${VR_RESULTS_GROUP:-$RUN_ID}" --drain-on-stop &
  UPLOADER_PID=$!
  log "uploader pid=$UPLOADER_PID"
}

stop_uploader() {
  [ -n "$UPLOADER_PID" ] || return 0
  local max="${VR_DRAIN_MAX_S:-900}"
  kill -TERM "$UPLOADER_PID" 2>/dev/null || true
  _wait_pid_timeout "$UPLOADER_PID" "$max" || true
  UPLOADER_PID=""
}

start_partial_heartbeat() {
  [ "$DRY" = 1 ] && return 0
  [ "$LOCAL" = 1 ] && return 0
  [ "$SYNC" = 1 ] || return 0
  [ "$IS_COLAB" = 1 ] && return 0
  local interval="${VR_PARTIAL_HEARTBEAT_S:-600}"
  [ "$interval" -gt 0 ] 2>/dev/null || return 0
  local stamp="/tmp/.vr_partial_hb_${RUN_ID}.stamp"
  (
    trap - EXIT TERM INT
    while sleep "$interval"; do
      vr-sync push-partial --run-id "$RUN_ID" --if-changed-stamp "$stamp" >/dev/null 2>&1 || true
    done
  ) &
  PARTIAL_HB_PID=$!
}

stop_partial_heartbeat() {
  [ -n "$PARTIAL_HB_PID" ] || return 0
  kill -TERM "$PARTIAL_HB_PID" 2>/dev/null || true
  wait "$PARTIAL_HB_PID" 2>/dev/null || true
  PARTIAL_HB_PID=""
}

quick_git_push() {
  local max="${VR_GIT_PUSH_MAX_S:-600}"
  local extra=()
  [ -n "${VR_PATCH_TAG:-}" ] && extra+=(--tag "$VR_PATCH_TAG")
  python3 -c "from velarun.storage.sync import DualTrackSync; DualTrackSync().clear_stale_git_locks()" >/dev/null 2>&1 || true
  if command -v timeout >/dev/null 2>&1; then
    timeout --signal=TERM --kill-after=30 "${max}s" vr-sync push --git-only "${extra[@]+"${extra[@]}"}"
    return $?
  fi
  vr-sync push --git-only "${extra[@]+"${extra[@]}"}" &
  _wait_pid_timeout $! "$max"
}

final_sync() {
  local bad=0
  if [ -z "${GIT_PUSH_STAMP:-}" ] || [ ! -f "$GIT_PUSH_STAMP" ]; then
    local extra=()
    [ -n "${VR_PATCH_TAG:-}" ] && extra+=(--tag "$VR_PATCH_TAG")
    if vr-sync push --git-only "${extra[@]+"${extra[@]}"}"; then
      [ -n "${GIT_PUSH_STAMP:-}" ] && : > "$GIT_PUSH_STAMP"
    else
      bad=1
    fi
  fi
  vr-sync push --b2-only || bad=1
  if [ -n "${VR_RCLONE_REMOTE:-}" ] && [ -n "${VR_STORE_DIR:-}" ] \
     && command -v rclone >/dev/null 2>&1; then
    rclone copy "$VR_STORE_DIR" "$VR_RCLONE_REMOTE" --transfers 8 \
      || log "[warn] rclone backup copy failed"
  fi
  return "$bad"
}

_sync_fail_grace_wait() {
  local grace="${VR_SYNC_FAIL_GRACE_S:-600}"
  local remind="${VR_SYNC_FAIL_REMIND_S:-180}"
  local keep_file="/tmp/.vr_keep_${RUN_ID}"
  [ "$grace" -le 0 ] 2>/dev/null && return 1
  local elapsed=0 step
  while [ "$elapsed" -lt "$grace" ]; do
    if [ -f "$keep_file" ]; then
      log "manual keep-alive marker detected ($keep_file); skipping auto-shutdown"
      return 0
    fi
    step="$remind"
    [ $((grace - elapsed)) -lt "$step" ] && step=$((grace - elapsed))
    sleep "$step"
    elapsed=$((elapsed + step))
    if [ "$elapsed" -lt "$grace" ]; then
      notify warn "sync-fail grace" --detail "Remaining $((grace - elapsed))s before shutdown; touch $keep_file to keep alive"
    fi
  done
  [ -f "$keep_file" ]
}

finalize() {
  [ "$_FINALIZED" = 1 ] && return 0
  _FINALIZED=1
  local rc=$?
  local total=$(( $(date +%s) - START_TS ))
  set +e
  trap - EXIT TERM INT
  stop_partial_heartbeat
  [ "$DRY" = 1 ] && { log "[dry-run] skipping finalize"; return 0; }
  [ "$LOCAL" = 1 ] && { log "[local] skipping sync/notify/shutdown"; return 0; }

  export GIT_PUSH_STAMP="/tmp/.vr_git_pushed.$$"
  export VR_GIT_SALVAGE_STAMP="/tmp/.vr_git_salvage.$$"
  rm -f "$GIT_PUSH_STAMP" "$VR_GIT_SALVAGE_STAMP"

  # On graceful deadline exit (rc=85) or failure, hand off *.partial.jsonl checkpoints first
  if [ "$SYNC" = 1 ] && [ "$rc" != "0" ]; then
    vr-sync push-partial --run-id "$RUN_ID" || true
  fi

  if [ "$SYNC" = 1 ]; then
    if quick_git_push; then
      : > "$GIT_PUSH_STAMP"
    fi
  fi
  stop_uploader

  local sync_txt="sync skipped (--no-sync)"
  local sync_total_fail=0
  if [ "$SYNC" = 1 ]; then
    _sync_to() {
      (
        trap - EXIT TERM INT
        final_sync
      ) &
      _wait_pid_timeout $! 900
    }
    if _sync_to || _sync_to; then
      sync_txt="git and persistent store synced"
    elif [ -f "$VR_GIT_SALVAGE_STAMP" ]; then
      sync_txt="pushed to salvage branch ($(cat "$VR_GIT_SALVAGE_STAMP" 2>/dev/null || echo salvage))"
      notify warn "finalize salvage" --detail "$sync_txt" --total "$total"
    else
      sync_txt="final sync failed twice"
      sync_total_fail=1
      notify fail "finalize sync" --detail "$sync_txt" --total "$total"
    fi
  fi

  if [ "$rc" = "85" ]; then
    log "graceful session deadline exit (rc=85); partial checkpoints & artifacts synced"
    notify warn "deadline stop (rc=85)" --detail "$sync_txt" --total "$total"
  elif [ "$rc" != "0" ]; then
    notify fail "run" --total "$total" --tail "$LOG:15"
    if [ "$SYNC" = 1 ]; then
      vr-sync push-fail --run-id "$RUN_ID" --log "$LOG" --log-dir "$LOG_DIR" || true
    fi
  fi

  if [ "$sync_total_fail" = "1" ] && [ "$KEEP_POD" != "1" ]; then
    if _sync_fail_grace_wait; then
      KEEP_POD=1
    fi
  fi

  if [ "$KEEP_POD" = "1" ]; then
    notify shutdown --rc "$rc" --total "$total" --detail "$sync_txt" --keep
    rm -f "$NOTIFY_ENV" "$GIT_PUSH_STAMP" "$VR_GIT_SALVAGE_STAMP"
    return 0
  fi
  notify shutdown --rc "$rc" --total "$total" --detail "$sync_txt"
  rm -f "$NOTIFY_ENV" "$GIT_PUSH_STAMP" "$VR_GIT_SALVAGE_STAMP"
  stop_pod
}

mkdir -p "$LOG_DIR"

if [ "$DRY" = 0 ] && [ "$NO_TMUX" = 0 ] && [ -z "${TMUX:-}" ] \
   && [ -t 0 ] && command -v tmux >/dev/null 2>&1; then
  write_notify_env
  export VR_NOTIFY_ENV="$NOTIFY_ENV"

  if [ "$LOCAL" != 1 ] && [ "${VR_NO_REAP:-0}" != "1" ]; then
    reap_preflight
    if tmux has-session -t "=$SESSION" 2>/dev/null; then
      tmux kill-session -t "=$SESSION" || true
    fi
  fi

  if tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "[$NS] tmux session '$SESSION' already exists; attach with: tmux attach -t $SESSION" >&2
    rm -f "$NOTIFY_ENV"
    exit 1
  fi

  inner=(--no-tmux --entry "$ENTRY")
  [ "$SKIP_BOOT" = 1 ] && inner+=(--skip-bootstrap)
  [ "$KEEP_POD" = 1 ] && inner+=(--keep-pod)
  [ "$SYNC" = 0 ] && inner+=(--no-sync)
  inner+=("${PASS[@]+"${PASS[@]}"}")

  printf -v cmd 'cd %q && ' "$ROOT"
  cmd+="if [ -f '$NOTIFY_ENV' ]; then . '$NOTIFY_ENV'; fi; "
  printf -v envs 'export VR_RUN_ID=%q VR_RUN_START_TS=%q VR_NAMESPACE=%q VR_NOTIFY_ENV=%q VR_RUN_LOCAL=%q; ' \
    "$RUN_ID" "$START_TS" "$NS" "$NOTIFY_ENV" "$LOCAL"
  cmd+="$envs"
  cmd+='bash run.sh'
  for a in "${inner[@]}"; do printf -v q ' %q' "$a"; cmd+="$q"; done
  cmd+="; rc=\$?; echo \"[$NS] exited rc=\$rc (pane held 300s)\"; sleep 300"

  tmux new-session -d -s "$SESSION" "$cmd"
  tmux_ui
  sleep 2
  if tmux has-session -t "=$SESSION" 2>/dev/null; then
    tmux attach -t "$SESSION" || exit 0
    exit 0
  fi
  echo "[$NS] tmux session exited immediately (check $LOG_DIR/run_*.log)" >&2
  exit 1
fi

TS="$(date -u +%Y%m%d-%H%M%S)"
LOG="${VR_RUN_LOG:-$LOG_DIR/run_$TS.log}"
exec > >(tee -a "$LOG") 2>&1
trap finalize EXIT
trap 'exit 143' TERM INT

log "run_id=$RUN_ID entry=$ENTRY"

if [ "$DRY" = 0 ] && [ "$LOCAL" != 1 ] && [ "$SKIP_BOOT" != 1 ]; then
  if [ -f "$ROOT/bootstrap.sh" ]; then
    export VR_WORKDIR="${VR_WORKDIR:-$(dirname "$ROOT")}"
    bash "$ROOT/bootstrap.sh"
  fi
fi

start_uploader
start_partial_heartbeat

set +e
_MAX_H="${VR_MAX_HOURS:-24}"
_MAX_SEC="$(python3 -c "h=float('${_MAX_H}'); pad=1800 if '${IS_COLAB}'=='1' else 3600; print(int(h*3600 + pad))")"
RUNNER=(python3 "$ENTRY" "${PASS[@]+"${PASS[@]}"}")
case "$ENTRY" in
  *.sh) RUNNER=(bash "$ENTRY" "${PASS[@]+"${PASS[@]}"}") ;;
esac
if command -v timeout >/dev/null 2>&1; then
  timeout --signal=TERM --kill-after=180 "${_MAX_SEC}s" "${RUNNER[@]}"
else
  "${RUNNER[@]}"
fi
RC=$?
set -e
log "entry exited rc=$RC"
exit "$RC"
