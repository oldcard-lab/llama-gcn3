#!/usr/bin/env bash
# Device check, one backend op suite, and a greedy completion against a server.
# Usage: selftest.sh        (start serve.sh first for the completion part)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
die() { echo "error: $*" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 ||
  die "python3 is required to parse the server's JSON responses (install python3)"

IDX=$(timeout -k 10 120 bash "$SCRIPT_DIR/preflight.sh" --device-only) ||
  die "device query did not finish within 120 s"
echo "RADV Vulkan device index: $IDX"

BIN_DIR=${LLAMA_BIN_DIR:-$HOME/llama-gcn/build/bin}
TBO=$BIN_DIR/test-backend-ops
[ -x "$TBO" ] || die "test-backend-ops not found at $TBO (run install.sh)"

echo "== test-backend-ops MUL_MAT on Vulkan$IDX"
OUT=$(mktemp)
CLEAN=("$OUT")
trap 'rm -f "${CLEAN[@]}"' EXIT
RC=0
# Like gate.sh: GGML_VK_VISIBLE_DEVICES renumbers the Vulkan devices, so the
# test runs without it and uses the physical RADV index preflight reported.
# A hard timeout with a kill-after: a wedged GPU test must not hang the check.
TBO_TIMEOUT=${TBO_TIMEOUT:-900}
timeout -k 10 "$TBO_TIMEOUT" env -u GGML_VK_VISIBLE_DEVICES "$TBO" test -b "Vulkan$IDX" -o MUL_MAT >"$OUT" 2>&1 || RC=$?
if [ "$RC" -eq 124 ] || [ "$RC" -eq 137 ]; then
  echo "test-backend-ops did not finish within ${TBO_TIMEOUT} s" >&2
fi
PLAIN=$(sed 's/\x1b\[[0-9;]*m//g' "$OUT")
# Count only the RADV device's block: test-backend-ops prints one "Backend i/n: NAME"
# section per backend, and OK lines from another backend must not inflate the count.
BLOCK=$(awk -v target="Vulkan$IDX" '
  /^Backend [0-9]+\/[0-9]+:/ {
    line = $0
    sub(/^Backend [0-9]+\/[0-9]+: /, "", line)
    inblk = (line == target)
    next
  }
  inblk { print }
' <<<"$PLAIN")
if [ -z "$BLOCK" ]; then
  echo "no Vulkan$IDX block in the test-backend-ops output" >&2
fi
OK=$(grep -cE '\): OK[[:space:]]*$' <<<"$BLOCK" || true)
FAIL=$(grep -cE '\): FAIL[[:space:]]*$' <<<"$BLOCK" || true)
echo "  $OK ok, $FAIL failed (exit $RC)"
if [ "$OK" -eq 0 ]; then
  echo "no GPU cases executed on Vulkan$IDX (RADV); a skipped backend is not a pass" >&2
fi
if [ "$RC" -ne 0 ] || [ "$FAIL" -ne 0 ] || [ "$OK" -eq 0 ]; then
  echo "--- last lines ---" >&2
  tail -n 20 <<<"$PLAIN" >&2
  exit 1
fi

echo "== greedy completion"
PORT=${PORT:-8080}
PROMPT="The capital of France is"
if ! timeout -k 5 10 curl -fsS --max-time 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "no server on 127.0.0.1:$PORT; failing the completion check (start serve.sh)" >&2
  exit 1
fi
REQ=(curl -fsS --max-time 120 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json')
if [ -n "${LLAMA_API_KEY_FILE:-}" ] || [ -n "${LLAMA_API_KEY:-}" ]; then
  if [ -n "${LLAMA_API_KEY_FILE:-}" ]; then
    [ -f "$LLAMA_API_KEY_FILE" ] || die "LLAMA_API_KEY_FILE not found: $LLAMA_API_KEY_FILE"
    # the first usable key, read the way serve.sh normalizes the file (no CR, trimmed, no blank or comment lines)
    KEY=$(tr -d '\r' < "$LLAMA_API_KEY_FILE" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' | grep -vE '^(#|$)' | head -1 || true)
    [ -n "$KEY" ] || die "LLAMA_API_KEY_FILE has no usable key: $LLAMA_API_KEY_FILE"
  else
    KEY=$LLAMA_API_KEY
  fi
  HDR=$(mktemp)
  CLEAN+=("$HDR")
  printf 'Authorization: Bearer %s\n' "$KEY" > "$HDR"
  REQ+=(-H @"$HDR")
fi
RESP=$(timeout -k 10 150 "${REQ[@]}" -d "{\"prompt\":\"$PROMPT\",\"n_predict\":32,\"temperature\":0}")
EXPECTED=${EXPECTED:-Paris}
printf '%s' "$RESP" | python3 -c '
import json, sys
expected = sys.argv[1] if len(sys.argv) > 1 else "Paris"
try:
    r = json.load(sys.stdin)
except ValueError:
    sys.exit("completion is not JSON")
if not isinstance(r, dict):
    sys.exit("completion is not a JSON object")
t = r.get("timings") or {}
text = r.get("content")
n = t.get("predicted_n", 0)
if not isinstance(text, str) or not text.strip():
    sys.exit("completion returned no text")
if expected.lower() not in text.lower():
    sys.exit("completion does not contain the expected answer %r: %r" % (expected, text))
if not isinstance(n, (int, float)) or n <= 0:
    sys.exit("completion returned predicted_n %r" % (n,))
print("  text: %r" % text)
print("  %.2f tokens/s (%d tokens in %.0f ms)" % (
    t.get("predicted_per_second", 0.0),
    n,
    t.get("predicted_ms", 0.0)))
' "$EXPECTED" || die "greedy completion check failed"
