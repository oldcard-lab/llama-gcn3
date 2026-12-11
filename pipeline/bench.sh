#!/usr/bin/env bash
# Short and sustained llama-bench with a 1 Hz heat/clock log.
# Usage: bench.sh MODEL        (a GGUF path, or a key from models.tsv)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODELS_DIR=${MODELS_DIR:-$HOME/models}
MODEL_ARG=${1:?usage: bench.sh MODEL}
die() { echo "error: $*" >&2; exit 1; }

MODEL=$MODEL_ARG
if [ ! -f "$MODEL" ]; then
  FILE=$(awk -F'\t' -v key="$MODEL_ARG" '$1 == key { print $3; exit }' "$SCRIPT_DIR/models.tsv")
  [ -n "$FILE" ] || die "not a file or a model key: $MODEL_ARG"
  MODEL=$MODELS_DIR/$FILE
fi
[ -f "$MODEL" ] || die "model not found: $MODEL"

IDX=$(bash "$SCRIPT_DIR/preflight.sh" --device-only)
export GGML_VK_VISIBLE_DEVICES=$IDX
echo "using RADV Vulkan device $IDX"

BIN_DIR=${LLAMA_BIN_DIR:-$HOME/llama-gcn/build/bin}
BENCH=$BIN_DIR/llama-bench
[ -x "$BENCH" ] || die "llama-bench not found at $BENCH (run install.sh)"

OUT=${OUT_DIR:-$PWD/bench-results}/$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
echo "results: $OUT"

rd() { if [ -r "$1" ]; then cat "$1"; else echo NA; fi; }
hwmon_by_name() {
  local h
  for h in /sys/class/hwmon/hwmon*; do
    [ -r "$h/name" ] || continue
    if [ "$(cat "$h/name" 2>/dev/null)" = "$1" ]; then printf '%s\n' "$h"; return 0; fi
  done
  return 1
}
CPU_HW=$(hwmon_by_name coretemp || true)
GPU_HW=$(hwmon_by_name amdgpu || true)
SCLK=
for f in /sys/class/drm/card*/device/pp_dpm_sclk; do
  [ -r "$f" ] || continue
  if grep -q amdgpu "$(dirname "$f")/uevent" 2>/dev/null; then SCLK=$f; break; fi
done

echo "governor $(rd /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" \
     "aspm $(rd /sys/module/pcie_aspm/parameters/policy)"

LOG=$OUT/heat.csv
logger() {
  echo "t_s,cpu_c,gpu_c,cpu_mhz,sclk" > "$LOG"
  local t0 t c g m s
  t0=$(date +%s)
  while :; do
    t=$(( $(date +%s) - t0 ))
    c=NA; g=NA; m=NA; s=NA
    if [ -n "$CPU_HW" ] && [ -r "$CPU_HW/temp1_input" ]; then
      c=$(( $(cat "$CPU_HW/temp1_input") / 1000 ))
    fi
    if [ -n "$GPU_HW" ] && [ -r "$GPU_HW/temp1_input" ]; then
      g=$(( $(cat "$GPU_HW/temp1_input") / 1000 ))
    fi
    if [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq ]; then
      m=$(( $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) / 1000 ))
    fi
    if [ -n "$SCLK" ]; then
      s=$(grep '\*' "$SCLK" | awk '{print $2}' | head -1)
      [ -n "$s" ] || s=NA
    fi
    echo "$t,$c,$g,$m,$s" >> "$LOG"
    sleep 1
  done
}

summ() {
  awk -F, 'NR > 1 && $1 >= 30 {
      n++
      if ($2 != "NA") { c += $2; nc++; if ($2 > mc) mc = $2 }
      if ($3 != "NA") { g += $3; ng++; if ($3 > mg) mg = $3 }
      if ($5 != "NA") { s = $5; sub(/Mhz/, "", s); k += s; ns++ }
    }
    END {
      if (!n) { print "  no samples after 30 s"; exit }
      printf "  after 30 s (n=%d): cpu mean %.1f max %d C, gpu mean %.1f max %d C, sclk mean %.0f MHz\n",
        n, (nc ? c / nc : 0), mc, (ng ? g / ng : 0), mg, (ns ? k / ns : 0)
    }' "$1"
}

echo "cooldown 120 s"
sleep 120

logger &
LOG_PID=$!
trap 'kill "$LOG_PID" 2>/dev/null || true' EXIT

echo "== short: pp512 / tg128"
"$BENCH" -m "$MODEL" -ngl 99 -p 512 -n 128 -r 1 > "$OUT/short.txt" 2>&1
grep -E '\| *(pp|tg)' "$OUT/short.txt" || true

echo "== sustained: tg512"
"$BENCH" -m "$MODEL" -ngl 99 -p 0 -n 512 -r 1 --no-warmup > "$OUT/sustained.txt" 2>&1
grep -E '\| *tg' "$OUT/sustained.txt" || true

kill "$LOG_PID" 2>/dev/null || true
wait "$LOG_PID" 2>/dev/null || true
trap - EXIT

echo "== heat"
summ "$LOG"
echo "done: $OUT"
