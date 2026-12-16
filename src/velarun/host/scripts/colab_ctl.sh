#!/usr/bin/env bash
# Google Colab Pro+ controller (run from WSL2/Linux with google-colab-cli installed).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_colab_bin() {
  if [ -n "${COLAB_BIN:-}" ] && [ -x "${COLAB_BIN}" ]; then
    echo "$COLAB_BIN"; return 0
  fi
  command -v colab 2>/dev/null && return 0
  for p in "$HOME/.local/bin/colab"; do
    [ -x "$p" ] && { echo "$p"; return 0; }
  done
  return 1
}

colab_cmd() {
  "$COLAB_BIN" --auth="${COLAB_AUTH:-oauth2}" "$@"
}

usage() {
  cat <<'EOF'
Usage: bash colab_ctl.sh <subcommand> [options]

Subcommands:
  auth                        Verify OAuth2 & quota
  run | start [opts] [-- ...] Launch supervised GPU runtime (auto-stops on exit)
    -s, --session <name>      Session name (default VR_COLAB_SESSION or velarun)
        --gpu <type>          A100|L4|T4|H100 (default A100)
        --no-high-mem         Do not request high-RAM VM
        --no-mount            Skip Google Drive mount check
        --detach              Start remote watchdog detached
        --keep-pod            Keep runtime alive after completion
  mount [-s <name>] [path]    Mount Google Drive interactively
  status [-s <name>]          Check GPU, CU usage, and live status
  logs [-s <name>] [-n N]     Tail latest remote log
  console [-s <name>] [-- cmd] Open WebSocket SSH console
  url [-s <name>] [--open]    Print or open session URL
  stop [-s <name>]            Stop Colab session immediately
EOF
}

[ $# -lt 1 ] && { usage; exit 1; }
SUB="$1"; shift
case "$SUB" in -h|--help|help) usage; exit 0 ;; esac

COLAB_BIN="$(find_colab_bin)" || {
  echo "[colab_ctl] google-colab-cli ('colab') not found" >&2
  exit 127
}

DEFAULT_SESSION="${VR_COLAB_SESSION:-velarun}"

case "$SUB" in
  auth) colab_cmd whoami; colab_cmd usage || true ;;
  stop)
    SESSION="$DEFAULT_SESSION"
    while [ $# -gt 0 ]; do
      case "$1" in -s|--session) SESSION="${2:?}"; shift 2 ;; *) shift ;; esac
    done
    colab_cmd stop -s "$SESSION"
    ;;
  url)
    SESSION="$DEFAULT_SESSION"; EXTRA=()
    while [ $# -gt 0 ]; do
      case "$1" in -s|--session) SESSION="${2:?}"; shift 2 ;; *) EXTRA+=("$1"); shift ;; esac
    done
    colab_cmd url -s "$SESSION" "${EXTRA[@]+"${EXTRA[@]}"}"
    ;;
  mount)
    SESSION="$DEFAULT_SESSION"; MNT="/content/drive"
    while [ $# -gt 0 ]; do
      case "$1" in -s|--session) SESSION="${2:?}"; shift 2 ;; *) MNT="$1"; shift ;; esac
    done
    colab_cmd drivemount -s "$SESSION" "$MNT"
    ;;
  console)
    SESSION="$DEFAULT_SESSION"; ARGS=()
    while [ $# -gt 0 ]; do
      case "$1" in -s|--session) SESSION="${2:?}"; shift 2 ;; --) ARGS+=("$@"); break ;; *) ARGS+=("$1"); shift ;; esac
    done
    colab_cmd ssh -s "$SESSION" "${ARGS[@]+"${ARGS[@]}"}"
    ;;
  status)
    SESSION="$DEFAULT_SESSION"
    while [ $# -gt 0 ]; do
      case "$1" in -s|--session) SESSION="${2:?}"; shift 2 ;; *) shift ;; esac
    done
    colab_cmd usage || true
    colab_cmd sessions || true
    colab_cmd status -s "$SESSION" 2>/dev/null || true
    ;;
  logs)
    SESSION="$DEFAULT_SESSION"; LINES=40
    while [ $# -gt 0 ]; do
      case "$1" in -s|--session) SESSION="${2:?}"; shift 2 ;; -n|--lines) LINES="${2:?}"; shift 2 ;; *) shift ;; esac
    done
    colab_cmd exec -s "$SESSION" --timeout 20 --env "VR_TAIL_N=$LINES" <<'PY'
import glob, os
n = int(os.environ.get("VR_TAIL_N", "40"))
logs = sorted(glob.glob("/content/*/logs/runner/run_*.log"), key=os.path.getmtime)
if logs:
    lines = open(logs[-1], encoding="utf-8", errors="replace").readlines()
    print("".join(lines[-n:]))
PY
    ;;
  run|start)
    SESSION="$DEFAULT_SESSION"; GPU="A100"; HIGH_MEM=1; NO_MOUNT=0; DETACH=0
    KEEP_POD="${VR_KEEP_POD:-0}"; PASS=()
    while [ $# -gt 0 ]; do
      case "$1" in
        -s|--session) SESSION="${2:?}"; shift 2 ;;
        --gpu) GPU="${2:?}"; shift 2 ;;
        --no-high-mem) HIGH_MEM=0; shift ;;
        --no-mount) NO_MOUNT=1; shift ;;
        --detach) DETACH=1; shift ;;
        --keep-pod) KEEP_POD=1; shift ;;
        --) shift; PASS+=("$@"); break ;;
        *) PASS+=("$1"); shift ;;
      esac
    done
    cleanup_stop() {
      if [ "$DETACH" = 0 ] && [ "$KEEP_POD" != 1 ]; then
        colab_cmd stop -s "$SESSION" >/dev/null 2>&1 || true
      fi
    }
    trap cleanup_stop EXIT INT TERM
    if ! colab_cmd status -s "$SESSION" >/dev/null 2>&1; then
      new_args=(-s "$SESSION" --gpu "$GPU")
      [ "$HIGH_MEM" = 1 ] && [ "${GPU^^}" != "L4" ] && new_args+=(--high-mem)
      colab_cmd new "${new_args[@]}"
    fi
    WD_ARGS=""
    [ "$KEEP_POD" = 1 ] && WD_ARGS="--keep-pod"
    [ "$NO_MOUNT" = 1 ] && WD_ARGS="${WD_ARGS:+$WD_ARGS }--skip-drive-check"
    if [ ${#PASS[@]} -gt 0 ]; then
      WD_ARGS="${WD_ARGS:+$WD_ARGS }--"
      for a in "${PASS[@]}"; do WD_ARGS="$WD_ARGS $(printf '%q' "$a")"; done
    fi
    if [ "$DETACH" = 1 ]; then
      colab_cmd exec -s "$SESSION" --timeout 30 --env "VR_WATCHDOG_ARGS=$WD_ARGS" <<'PY'
import os, subprocess
env = dict(os.environ, VR_PLATFORM="colab")
log_f = open("/tmp/vr_watchdog_nohup.log", "ab")
p = subprocess.Popen(["vr-watchdog"], stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
print(f"remote detached watchdog pid={p.pid}")
PY
    else
      colab_cmd exec -s "$SESSION" --timeout 0 --env "VR_WATCHDOG_ARGS=$WD_ARGS" -- vr-watchdog
    fi
    ;;
  *) echo "[colab_ctl] unknown subcommand: $SUB" >&2; usage; exit 2 ;;
esac
