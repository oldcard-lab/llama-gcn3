#!/usr/bin/env bash
# Run llama-server for a profile, with the RADV device selected and a bounded warm-up.
# Usage: serve.sh PROFILE      (a name in profiles/, or a path to an env file)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
die() { echo "error: $*" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 ||
  die "python3 is required to parse the server's JSON responses (install python3)"

PROFILE_ARG=${1:?usage: serve.sh PROFILE}
if [ -f "$PROFILE_ARG" ]; then
  PROFILE_FILE=$PROFILE_ARG
elif [ -f "$SCRIPT_DIR/profiles/$PROFILE_ARG.conf" ]; then
  PROFILE_FILE=$SCRIPT_DIR/profiles/$PROFILE_ARG.conf
elif [ -f "$SCRIPT_DIR/profiles/$PROFILE_ARG.env" ]; then
  PROFILE_FILE=$SCRIPT_DIR/profiles/$PROFILE_ARG.env
elif [ -f "$SCRIPT_DIR/profiles/$PROFILE_ARG" ]; then
  PROFILE_FILE=$SCRIPT_DIR/profiles/$PROFILE_ARG
else
  die "profile not found: $PROFILE_ARG (looked in $SCRIPT_DIR/profiles)"
fi

MODEL=
CTX=
NP=
WEIGHT_SPLIT=
TURBO=
EXTRA_ARGS=()
# A profile decides the split: do not inherit one from the caller's shell.
unset LLAMA_WEIGHT_SPLIT
# shellcheck source=/dev/null
. "$PROFILE_FILE"
: "${MODEL:?profile must set MODEL}"
: "${CTX:?profile must set CTX}"
: "${NP:?profile must set NP}"
[ -f "$MODEL" ] || die "model not found: $MODEL (run fetch-model.sh)"
PORT=${PORT:-8080}

# One readiness budget covers the device query, the health wait and the warm-up.
READY_TIMEOUT=${READY_TIMEOUT:-300}
DEADLINE=$(( $(date +%s) + READY_TIMEOUT ))

REMAIN=$(( DEADLINE - $(date +%s) ))
[ "$REMAIN" -gt 0 ] || die "no time left for the device query within ${READY_TIMEOUT} s"
IDX=$(timeout "$REMAIN" bash "$SCRIPT_DIR/preflight.sh" --device-only) ||
  die "device query failed or timed out within ${READY_TIMEOUT} s"
export GGML_VK_VISIBLE_DEVICES=$IDX
echo "using RADV Vulkan device $IDX"

# GPU wait policy. Best measured: the CPU wake-up latency limit held by the optional
# llama-gcn-pmqos service, with plain blocking waits (faster and cooler than spinning, and batched
# decode scales). Without it, keep the patches' spin/sleep-poll wait, which avoids the same wake-up cost.
if [ -z "${GGML_VK_SPIN_WAIT:-}" ]; then
  if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet llama-gcn-pmqos.service; then
    export GGML_VK_SPIN_WAIT=0
    echo "wait policy: CPU wake-up latency limit active (llama-gcn-pmqos), blocking waits"
  else
    echo "wait policy: spin, then sleep-poll (install pipeline/pmqos for the faster blocking-wait mode)"
  fi
fi

# CPU turbo. A GPU-only profile sets TURBO=off: the CPU and the GPU share one cooler, and with turbo off the GPU
# keeps its clock (decode as fast or faster) and CPU work beside the server costs chat far less (docs/RESULTS-PUBLIC.md,
# "GPU chat server beside a CPU embedding server"). Weight-split profiles leave it on (the CPU computes part of every token there).
# LLAMA_GCN_TURBO=on|off in the environment overrides the profile. Needs the root helper from pipeline/turbo
# and passwordless sudo for it; without them the server runs with turbo unchanged and a warning.
TURBO=${LLAMA_GCN_TURBO:-$TURBO}
case "$TURBO" in ''|on|off) ;; *) die "TURBO must be on or off (got '$TURBO')" ;; esac
TURBO_HELPER=/usr/local/libexec/llama-gcn-turbo
TURBO_SET=0
# The helper tracks each serve.sh by its PID: overlapping servers keep turbo off until the last one leaves, and
# the original state is saved once. Releasing is harmless when this process holds nothing.
restore_turbo() {
  if [ "$TURBO_SET" = 1 ]; then
    # Cleared only on success, so a later exit path retries a failed release.
    if sudo -n "$TURBO_HELPER" release "$$"; then
      TURBO_SET=0
    else
      echo "warning: could not release CPU turbo ($TURBO_HELPER release $$)" >&2
    fi
  fi
}
if [ "$TURBO" = off ]; then
  if [ -x "$TURBO_HELPER" ]; then
    # Traps first: a signal or an exit right after the helper changes turbo must still release it. The full
    # traps installed before the server starts replace these and release too (cleanup).
    TURBO_SET=1
    trap restore_turbo EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    if ! sudo -n "$TURBO_HELPER" off "$$"; then
      restore_turbo
      echo "warning: profile asks for TURBO=off, but sudo -n $TURBO_HELPER failed; CPU turbo unchanged" >&2
    fi
  else
    echo "warning: profile asks for TURBO=off, but $TURBO_HELPER is not installed; CPU turbo unchanged" \
         "(install pipeline/turbo, see README)" >&2
  fi
fi

BIN=${LLAMA_SERVER:-}
FROM_PATH=0
if [ -z "$BIN" ]; then
  BIN_DIR_CAND=${LLAMA_BIN_DIR:-$HOME/llama-gcn/build/bin}
  for candidate in "$BIN_DIR_CAND/llama-server" \
                   "$(command -v llama-server 2>/dev/null || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
      BIN=$candidate
      case "$candidate" in
        "$BIN_DIR_CAND"/*) FROM_PATH=0 ;;
        *) FROM_PATH=1 ;;
      esac
      break
    fi
  done
fi
[ -n "$BIN" ] || die "llama-server not found; run install.sh or set LLAMA_SERVER"

# BUILD-ID (written by install.sh next to the binaries): the patch tree, the
# llama-server digest and the build date. A binary from PATH has no verified ID.
BUILD_ID=${LLAMA_BUILD_ID:-$(dirname "$BIN")/BUILD-ID}
if [ -f "$BUILD_ID" ]; then
  while IFS= read -r line; do echo "BUILD-ID: $line"; done < "$BUILD_ID"
else
  echo "BUILD-ID: absent next to $BIN"
fi
if [ "$FROM_PATH" = 1 ] && [ "${LLAMA_ALLOW_UNVERIFIED:-0}" != 1 ]; then
  die "$BIN comes from PATH, not a verified build; set LLAMA_ALLOW_UNVERIFIED=1 to use it anyway"
fi
if [ "$FROM_PATH" = 1 ]; then
  echo "warning: using an unverified llama-server from PATH" >&2
fi

# Effective knobs at start: the profile's context is the total across slots.
NGL=99
FA_MODE=auto
i=0
while [ "$i" -lt "${#EXTRA_ARGS[@]}" ]; do
  case "${EXTRA_ARGS[$i]}" in
    -ngl|--n-gpu-layers) NGL=${EXTRA_ARGS[$((i + 1))]:-$NGL}; i=$((i + 1)) ;;
    -ngl=*) NGL=${EXTRA_ARGS[$i]#-ngl=} ;;
    --n-gpu-layers=*) NGL=${EXTRA_ARGS[$i]#--n-gpu-layers=} ;;
    -fa|--flash-attn)
      case "${EXTRA_ARGS[$((i + 1))]:-}" in
        on|off|auto) FA_MODE=${EXTRA_ARGS[$((i + 1))]}; i=$((i + 1)) ;;
        *) FA_MODE=on ;;
      esac ;;
    -fa=*) FA_MODE=${EXTRA_ARGS[$i]#-fa=} ;;
    --flash-attn=*) FA_MODE=${EXTRA_ARGS[$i]#--flash-attn=} ;;
  esac
  i=$((i + 1))
done
echo "effective: $NP slot(s), context $CTX total ($((CTX / NP)) per slot), ngl $NGL, split ${WEIGHT_SPLIT:-off}, flash-attn $FA_MODE"

# --metrics exposes /metrics (127.0.0.1 only), which workload.py --check-serving reads for
# llamacpp:long_prefill_slots (patch 0014); it carries counters, never prompts or keys.
ARGS=(-m "$MODEL" -ngl 99 -c "$CTX" -np "$NP" --host 127.0.0.1 --port "$PORT" --metrics)

# llama-server keeps a host-RAM prompt cache of up to 8192 MiB by default; on a laptop that is a quarter of RAM and
# reads as a leak in a soak test (measured +70 MiB/min). Cap it; CACHE_RAM=0 disables it, -1 removes the limit.
ARGS+=(--cache-ram "${CACHE_RAM:-1024}")
# Prompt-cache entries of 1-70 MiB are evicted and re-added constantly; glibc keeps the freed mid-size blocks in
# its heap, and RSS climbed +30-40 MiB/h with the 1 GiB cache (+15 with 256 MiB, +4 with the cache off). Blocks of
# 1 MiB and more mmapped instead go back to the system when freed: +4 MiB/h with the 1 GiB cache over 3 h, same
# throughput (measured in a 3-hour soak). Set it to override.
export MALLOC_MMAP_THRESHOLD_=${MALLOC_MMAP_THRESHOLD_:-1048576}

# CPU + GPU weight split (patch 0005): WEIGHT_SPLIT=F keeps fraction F of each large weight on the GPU and
# computes the rest on the CPU at the same time. --fit cannot plan the split, so it is turned off.
if [ -n "${WEIGHT_SPLIT:-}" ]; then
  export LLAMA_WEIGHT_SPLIT=$WEIGHT_SPLIT
  ARGS+=(--fit off)
  echo "weight split: $WEIGHT_SPLIT of each split weight on the GPU, the rest on the CPU"
fi

# API key: never in an argv. LLAMA_API_KEY_FILE is a mode-600 file that the
# server reads, and curl gets its header from a mode-600 temp file.
KEY_FILE=${LLAMA_API_KEY_FILE:-}
TMP_FILES=()
cleanup() {
  local f
  restore_turbo   # first: a failing rm below must not skip it
  for f in "${TMP_FILES[@]:-}"; do
    if [ -n "$f" ]; then rm -f "$f" || true; fi
  done
}
trap cleanup EXIT
if [ -n "${LLAMA_API_KEY:-}" ] && [ -z "$KEY_FILE" ]; then
  echo "warning: LLAMA_API_KEY is copied to a mode-600 temp file; prefer LLAMA_API_KEY_FILE" >&2
  KEY_FILE=$(mktemp)
  TMP_FILES+=("$KEY_FILE")
  printf '%s\n' "$LLAMA_API_KEY" > "$KEY_FILE"
fi
HEADER_FILE=
if [ -n "$KEY_FILE" ]; then
  [ -f "$KEY_FILE" ] || die "LLAMA_API_KEY_FILE not found: $KEY_FILE"
  perm=$(stat -c %a "$KEY_FILE" 2>/dev/null || echo "?")
  [ "$perm" = 600 ] || die "LLAMA_API_KEY_FILE must be mode 600 (is $perm): $KEY_FILE"
  # The server and every client here must read the same keys: normalize once (drop CR, trim surrounding
  # whitespace, drop blank and comment lines) into a private file and hand that to the server. With zero usable
  # keys the server would accept unauthenticated requests, so such a file is refused before launching.
  KEY_NORM=$(mktemp)   # mode 600
  TMP_FILES+=("$KEY_NORM")
  tr -d '\r' < "$KEY_FILE" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' | grep -vE '^(#|$)' > "$KEY_NORM" || true
  KEY_VALUE=$(head -1 "$KEY_NORM")
  [ -n "$KEY_VALUE" ] || die "LLAMA_API_KEY_FILE has no usable key (only blank or comment lines): $KEY_FILE"
  ARGS+=(--api-key-file "$KEY_NORM")
  # The server also reads keys from its own environment (LLAMA_API_KEY, LLAMA_ARG_API_KEY_FILE) and adds them to the
  # file's: keep the normalized file the only source, so a rotated-out key stops working (LLAMA_ARG_API_KEY is
  # cleared too, in case a later server version reads it).
  unset LLAMA_API_KEY LLAMA_ARG_API_KEY LLAMA_ARG_API_KEY_FILE
  HEADER_FILE=$(mktemp)
  TMP_FILES+=("$HEADER_FILE")
  printf 'Authorization: Bearer %s\n' "$KEY_VALUE" > "$HEADER_FILE"
fi
ARGS+=("${EXTRA_ARGS[@]}")

stop_child() {
  # A signal between the background launch and SERVER_PID=$! leaves SERVER_PID
  # empty while the child already runs: fall back to the shell's own job.
  if [ -z "${SERVER_PID:-}" ]; then
    SERVER_PID=$(jobs -pr | head -1 || true)
  fi
  [ -n "${SERVER_PID:-}" ] || return 0
  local pid=$SERVER_PID
  STOPPING=1
  # TERM, up to 10 s to exit, then KILL, then reap: a stuck child must not hang the script.
  kill -TERM "$pid" 2>/dev/null || true
  local deadline=$(( $(date +%s) + 10 ))
  while kill -0 "$pid" 2>/dev/null && [ "$(date +%s)" -lt "$deadline" ]; do
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -KILL "$pid" 2>/dev/null || true
  fi
  wait "$pid" 2>/dev/null || true
  SERVER_PID=
}

# Install every trap before the child exists: a signal in the launch window must not
# orphan it. cleanup runs exactly once, from the EXIT trap (INT/TERM exit into it).
SERVER_PID=
STOPPING=0
trap 'stop_child; cleanup' EXIT
trap 'stop_child; exit 130' INT
trap 'stop_child; exit 143' TERM

echo "starting $BIN ${ARGS[*]}"
"$BIN" "${ARGS[@]}" &
SERVER_PID=$!

port_owner_pid() { # PORT
  # An empty lookup is normal (nothing owns the port yet), so no pipeline here may
  # abort the script under set -euo pipefail.
  local port=$1 out pid
  if command -v ss >/dev/null 2>&1; then
    out=$(ss -ltnp "sport = :$port" 2>/dev/null || true)
    pid=$(printf '%s\n' "$out" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2 || true)
  elif command -v lsof >/dev/null 2>&1; then
    out=$(lsof -nP -iTCP:"$port" -sTCP:LISTEN -t 2>/dev/null || true)
    pid=$(printf '%s\n' "$out" | head -1 || true)
  else
    pid=
  fi
  printf '%s' "$pid"
}
if ! command -v ss >/dev/null 2>&1 && ! command -v lsof >/dev/null 2>&1; then
  stop_child
  die "neither ss nor lsof found: cannot verify the server owns port $PORT"
fi

# Readiness: /health answers AND the child owns the port, within one budget.
HEALTH=http://127.0.0.1:$PORT/health
HEALTH_MAX=${HEALTH_MAX:-5}
READY=0
while :; do
  REMAIN=$(( DEADLINE - $(date +%s) ))
  [ "$REMAIN" -gt 0 ] || break
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    stop_child
    die "server exited before becoming ready"
  fi
  CURL_MAX=$HEALTH_MAX
  [ "$CURL_MAX" -gt "$REMAIN" ] && CURL_MAX=$REMAIN
  if curl -fsS --max-time "$CURL_MAX" "$HEALTH" >/dev/null 2>&1; then
    owner=$(port_owner_pid "$PORT")
    if [ "$owner" = "$SERVER_PID" ]; then
      READY=1
      break
    fi
    echo "warning: port $PORT is held by ${owner:-an unknown process}, not the server (pid $SERVER_PID)" >&2
  fi
  REMAIN=$(( DEADLINE - $(date +%s) ))
  [ "$REMAIN" -gt 0 ] || break
  SLEEP=1
  [ "$SLEEP" -gt "$REMAIN" ] && SLEEP=$REMAIN
  sleep "$SLEEP"
done
if [ "$READY" != 1 ]; then
  stop_child
  die "server did not become ready within ${READY_TIMEOUT} s"
fi

# One small request so the first real request is not a cold start. It must
# finish within the same budget and return text, or the server is not usable.
REMAIN=$(( DEADLINE - $(date +%s) ))
if [ "$REMAIN" -le 0 ]; then
  stop_child
  die "no time left for the warm-up within ${READY_TIMEOUT} s"
fi
WARM_MAX=${WARM_MAX:-120}
[ "$WARM_MAX" -lt "$REMAIN" ] && WARM_TIME=$WARM_MAX || WARM_TIME=$REMAIN
WARM=(curl -fsS --max-time "$WARM_TIME" "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json')
if [ -n "$HEADER_FILE" ]; then
  WARM+=(-H @"$HEADER_FILE")
fi
if ! WARM_RESP=$("${WARM[@]}" -d '{"prompt":"Hello","n_predict":8,"temperature":0}'); then
  stop_child
  die "warm-up request failed"
fi
# Parse the JSON properly: a regex over the body accepts malformed responses
# and can pick up a "content" from anywhere in the text.
if ! WARM_TEXT=$(printf '%s' "$WARM_RESP" | python3 -c '
import json, sys
try:
    r = json.loads(sys.stdin.read())
except ValueError:
    sys.exit(1)
if not isinstance(r, dict):
    sys.exit(1)
c = r.get("content")
if not isinstance(c, str) or not c:
    sys.exit(1)
print(c)
'); then
  stop_child
  die "warm-up returned no text"
fi

# Ownership was sampled before the warm-up; the child could have exited since
# and another listener could have answered the completion.
if ! kill -0 "$SERVER_PID" 2>/dev/null; then
  stop_child
  die "server exited after the warm-up"
fi
owner=$(port_owner_pid "$PORT")
if [ "$owner" != "$SERVER_PID" ]; then
  stop_child
  die "port $PORT is held by ${owner:-an unknown process}, not the server (pid $SERVER_PID) after the warm-up"
fi
echo "server ready on http://127.0.0.1:$PORT"

STATUS=0
wait "$SERVER_PID" || STATUS=$?
SERVER_PID=
# Any server exit that serve.sh did NOT ask for is a failure, so systemd restarts it.
# That includes 0 and 143: the pinned llama-server handles a stray TERM itself and
# returns 0, which Restart=on-failure would otherwise treat as a clean stop.
if [ "$STOPPING" -eq 0 ]; then
  echo "error: server exited with status $STATUS without being asked to stop" >&2
  exit 1
fi
exit "$STATUS"
