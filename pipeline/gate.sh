#!/usr/bin/env bash
# One-command correctness + performance regression gate for the Vulkan pipeline.
# Usage: gate.sh [--quick|--full] [--update-baseline] [--out DIR] [--allow-battery]
#                [--allow-aspm-powersave] [--candidate]
#
# Exit: 0 = every required stage measured and passed, 1 = a measurement failed
# or produced no evidence, 2 = could not run (missing binary/model/baseline,
# invalid config, no RADV device, on battery without --allow-battery).
#
# Each check writes raw output under $OUT/<check>/ and one row per metric to
# $OUT/results.tsv. Numbers are compared with pipeline/gate-baseline.tsv:
#   - performance: fails below value*(1-tolerance), NOTE above value*(1+tolerance);
#   - perplexity: fails outside its relative tolerance;
#   - KLD / same-top-p: fixed limits (mean KLD <= 0.01, same top p >= 97%).
# Any FAIL is repeated in $OUT/summary.txt with its detail and raw log path.
#
# A check may only PASS on positive evidence that it measured the right thing
# on the right device: missing, empty, truncated, skipped or failed-process
# output is FAIL (or SKIP with a reason for an optional item).
#
# This script deliberately does not use `set -e`: several steps are expected to
# fail (a timeout, the --fit refusal), so each one's exit code is checked.
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

MODE=quick
UPDATE=0
OUT=
ALLOW_BATTERY=0
ALLOW_ASPM=0
CANDIDATE=0
IDX=
DEV=

MODELS_DIR=${MODELS_DIR:-$HOME/models}
BIN_DIR=${LLAMA_BIN_DIR:-$HOME/llama-gcn/build/bin}
PATCH_DIR=${PATCH_DIR:-$SCRIPT_DIR/../patches-vulkan}
BASELINE=${GATE_BASELINE:-$SCRIPT_DIR/gate-baseline.tsv}
TEXT=$SCRIPT_DIR/data/ppl-text.txt
# SHA-256 of the canonical LF corpus (REFERENCES.md, 7689 bytes). Pinned so a
# drifted corpus fails instead of silently changing every perplexity.
TEXT_SHA256=${TEXT_SHA256:-57e3a1a8c422645f4a0c1bf64f41420991ff62b5a265acb66e9d4acee57dc23f}

T_ENV=${T_ENV:-120}
T_TBO_QUICK=${T_TBO_QUICK:-1800}
T_TBO_FULL=${T_TBO_FULL:-10800}
T_PPL=${T_PPL:-1800}
T_FIT=${T_FIT:-900}
T_RESULTS=${T_RESULTS:-900}
T_BENCH=${T_BENCH:-1200}
T_BATCH=${T_BATCH:-1800}
T_SERVER_START=${T_SERVER_START:-300}
T_SERVER_REQ=${T_SERVER_REQ:-600}
COOLDOWN=${COOLDOWN:-60}
PPL_TOL=${PPL_TOL:-0.005}
PERF_TOL=${PERF_TOL:-0.07}
PERF_TOL_BATCH2=${PERF_TOL_BATCH2:-0.25}
SERVER_TOL=${SERVER_TOL:-0.10}
SERVER_TOKENS=${SERVER_TOKENS:-128}
PERF_QUICK_KEY=qwen3-4b-q4km
MODEL_KEYS=(qwen3-4b-q4km gemma3-1b-q4km llama31-8b-q4km)
EIGHTB_KEYS=(qwen3-8b-q4km llama31-8b-q4km)
# Every executable this gate runs: BUILD-ID must name each one with a digest.
GATE_BINS=(llama-server llama-bench llama-batched-bench llama-perplexity llama-results test-backend-ops)
# Fixed prompt for the float32 logits (llama-results) check: short and
# tokenizer-stable, so every model and backend sees the same text.
RESULTS_PROMPT="The quick brown fox jumps over the lazy dog."
# A CPU-vs-Vulkan NMSE is not the 1e-6 same-backend mark: the CPU backend
# quantizes activations to 8 bits, so it differs by design. While the baseline
# row is unseeded the limit is NMSE_DEFAULT_LIMIT (0.02); once --update-baseline
# records a measurement, the limit is that value widened by its tolerance
# (default 50%, i.e. 2x, for run-to-run variation).
NMSE_DEFAULT_LIMIT=${NMSE_DEFAULT_LIMIT:-0.02}  # CPU vs Vulkan measured 4.3e-3..8.9e-3 (2026-12-06)
NMSE_TOL=${NMSE_TOL:-0.5}

declare -A COUNTS=()
declare -A STAGE=()
FAILS=()
CLEANUP_PIDS=()
HEAT_SUMMARY=
PERF_LOG=
LOG_PID=
PRODUCER_ERR=
VRAM_MIB_CACHE=
# Metric names whose producer verdict failed (device, arm, split or exit), so
# --update-baseline must never promote them even if a later row parsed a number.
PROMOTE_BAD=" "
mark_promote_bad() { PROMOTE_BAD+="$1 "; }
promote_bad() { case "$PROMOTE_BAD" in *" $1 "*) return 0 ;; esac; return 1; }

# A build-identification problem is a FAIL in a certifying run (the default).
# --candidate is explicitly non-certifying: it logs the same problem as a NOTE
# and is refused together with --update-baseline.
build_id_row() { # MEASURED BASELINE DETAIL
  if [ "$CANDIDATE" = 1 ]; then
    row environment build-tree "$1" "$2" "" NOTE "candidate run (non-certifying): $3"
  else
    row environment build-tree "$1" "$2" "" FAIL "$3"
  fi
}

# The same leniency for other completeness findings. A digest that does not
# match, an empty digest or a repointed link stay FAIL even in a candidate run.
identity_row() { # METRIC MEASURED BASE DETAIL
  if [ "$CANDIDATE" = 1 ]; then
    row environment "$1" "$2" "$3" "" NOTE "candidate run (non-certifying): $4"
  else
    row environment "$1" "$2" "$3" "" FAIL "$4"
  fi
}

usage() {
  cat <<'EOF'
usage: gate.sh [--quick|--full] [--update-baseline] [--out DIR] [--allow-battery]
                [--allow-aspm-powersave] [--candidate]

  --quick            14 backend op variants, every present model's perplexity/KL/NMSE, Qwen3-4B speed (default)
  --full             the whole test-backend-ops suite, every present model, 8B split runs
  --update-baseline  write validated numeric measurements to $OUT/gate-baseline.new.tsv and print the diff
  --out DIR          fresh results directory (default: ./gate-results/<timestamp>); must not exist
  --allow-battery    measure on battery anyway (numbers will be low)
  --allow-aspm-powersave  measure even when PCIe ASPM is powersave/powersupersave
  --candidate        non-certifying run: a missing BUILD-ID, missing digest or tree
                     mismatch is a NOTE instead of a FAIL; never updates the baseline

Environment: MODELS_DIR, LLAMA_BIN_DIR, PATCH_DIR, GATE_BASELINE, COOLDOWN,
             PPL_TOL, PERF_TOL, PERF_TOL_BATCH2, SERVER_TOL, NMSE_DEFAULT_LIMIT,
             NMSE_TOL, plus the T_* timeouts.
             TEXT_SHA256 overrides the pinned corpus digest (not recommended).
EOF
}

die2() { echo "gate: cannot run: $*" >&2; exit 2; }
note() { echo "== $*"; }
# Accept scientific notation too: NMSE is printed as %.3e.
is_num() { [[ ${1:-} =~ ^-?[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]]; }
is_pos() { is_num "$1" && awk -v v="$1" 'BEGIN { exit !(v > 0) }'; }
num_lt() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 < b + 0) }'; }
num_le() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 <= b + 0) }'; }
num_ge() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 >= b + 0) }'; }
abs_diff() { awk -v a="$1" -v b="$2" 'BEGIN { d = a - b; if (d < 0) d = -d; printf "%.6f", d }'; }

# --- results table ----------------------------------------------------------
row() { # CHECK METRIC MEASURED BASELINE TOLERANCE STATUS [DETAIL]
  local check=$1 metric=$2 measured=$3 base=$4 tol=$5 status=$6 detail=${7:-}
  if ! printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$check" "$metric" "$measured" "$base" "$tol" "$status" "$detail" >> "$OUT/results.tsv"; then
    echo "gate: cannot write $OUT/results.tsv" >&2
    exit 2
  fi
  COUNTS[$status]=$(( ${COUNTS[$status]:-0} + 1 ))
  if [ "$status" = FAIL ]; then
    FAILS+=("$check/$metric: $detail")
  fi
  printf '  %-4s %-40s %s\n' "$status" "$metric" "$measured"
}

mark_stage() { STAGE[$1]=$2; }

# Use a non-whitespace separator: `read` with IFS=tab collapses empty fields.
base_get() { # CHECK METRIC -> value US tolerance US unit US note
  awk -F'\t' -v c="$1" -v m="$2" \
    '$1 == c && $2 == m { printf "%s\x1f%s\x1f%s\x1f%s\n", $3, $4, $5, $6; exit }' "$BASELINE"
}

known_reason() { # TEST NAME (exact case identifier)
  awk -F'\t' -v n="$1" '$1 == "known_fail" && $2 == n { print $3; exit }' "$BASELINE"
}

# One header field of the baseline ("# series-tree <tree>", "# model-set ...",
# "# gpu ..."). Prints nothing when absent.
baseline_header() { # TAG
  awk -v t="$1" '
    $1 == "#" && $2 == t { sub(/^#[[:space:]]*[^[:space:]]+[[:space:]]*/, ""); print; exit }
  ' "$BASELINE"
}

# Reject a malformed baseline before it can coerce values to zero or hide rows.
# Values are validated by metric domain: KLD may be 0, "same top p" is a
# percentage, every other metric must be positive.
validate_baseline_file() { # FILE
  local file=$1 err
  [ -f "$file" ] || die2 "baseline not found: $file"
  err=$(awk -F'\t' '
    /^#/ || NF == 0 { next }
    $1 == "known_fail" {
      if (NF < 2 || $2 == "") { print "known_fail row needs a case name"; bad = 1 }
      next
    }
    {
      metrics++
      if (NF < 6) { print "row " NR ": needs 6 fields, has " NF; bad = 1; next }
      k = $1 SUBSEP $2
      if (k in seen) { print "row " NR ": duplicate key " $1 "/" $2; bad = 1 }
      seen[k] = 1
      if ($3 != "") {
        if ($3 !~ /^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$/) {
          print "row " NR ": non-numeric value " $3; bad = 1
        } else if ($2 ~ /^kld:/) {
          if ($3 + 0 < 0) { print "row " NR ": KLD must be >= 0: " $3; bad = 1 }
        } else if ($2 ~ /^topp:/) {
          if ($3 + 0 < 0 || $3 + 0 > 100) { print "row " NR ": same-top-p must be in [0,100]: " $3; bad = 1 }
        } else if ($3 + 0 <= 0) {
          print "row " NR ": baseline must be positive: " $3; bad = 1
        }
      }
      if ($4 != "" && ($4 !~ /^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$/ || $4 + 0 < 0 || $4 + 0 > 1)) {
        print "row " NR ": tolerance must be in [0,1]: " $4; bad = 1
      }
    }
    END {
      if (metrics == 0) { print "baseline has no metric rows"; bad = 1 }
      exit bad
    }
  ' "$file" 2>&1)
  if [ -n "$err" ]; then
    printf 'gate: invalid baseline %s:\n%s\n' "$file" "$err" >&2
    exit 2
  fi
}
validate_baseline() { validate_baseline_file "$BASELINE"; }

# In certification mode (the default) a required comparison must have a usable
# baseline: a missing or unseeded row is exit 2, not a silent SKIP. Only
# --update-baseline may proceed without one.
require_coverage() { # CHECK METRIC
  [ "$UPDATE" = 1 ] && return 0
  local rec bv
  rec=$(base_get "$1" "$2")
  if [ -z "$rec" ]; then
    row gate "baseline:$2" "" "" "" FAIL "required comparison has no baseline row (run --update-baseline)"
    write_summary
    exit 2
  fi
  IFS=$'\x1f' read -r bv _ <<< "$rec"
  if ! is_num "$bv"; then
    row gate "baseline:$2" "" "" "" FAIL "required comparison baseline is unseeded (run --update-baseline)"
    write_summary
    exit 2
  fi
}

# Generic baseline comparison used by performance and server rows.
value_row() { # CHECK METRIC MEASURED DEFAULT_TOL [DETAIL]
  local check=$1 metric=$2 measured=$3 deftol=${4:-$PERF_TOL} detail=${5:-}
  local rec bv bt bu bn lo hi status
  rec=$(base_get "$check" "$metric")
  if [ -z "$rec" ]; then
    if is_num "$measured"; then
      row "$check" "$metric" "$measured" "" "$deftol" SKIP "valid measurement, no baseline row${detail:+; $detail}"
    else
      row "$check" "$metric" "${measured:-none}" "" "$deftol" FAIL "no measurement and no baseline row${detail:+; $detail}"
    fi
    return
  fi
  IFS=$'\x1f' read -r bv bt bu bn <<< "$rec"
  bt=${bt:-$deftol}
  if ! is_num "$measured"; then
    row "$check" "$metric" "${measured:-none}" "$bv" "$bt" FAIL "could not parse a number${detail:+; $detail}"
    return
  fi
  if ! is_num "$bv"; then
    row "$check" "$metric" "$measured" "$bv" "$bt" SKIP "valid measurement, baseline row unseeded${detail:+; $detail}"
    return
  fi
  lo=$(awk -v b="$bv" -v t="$bt" 'BEGIN { printf "%.4f", b * (1 - t) }')
  hi=$(awk -v b="$bv" -v t="$bt" 'BEGIN { printf "%.4f", b * (1 + t) }')
  if num_lt "$measured" "$lo"; then status=FAIL
  elif num_lt "$hi" "$measured"; then status=NOTE
  else status=PASS; fi
  row "$check" "$metric" "$measured" "$bv" "$bt" "$status" "range ${lo}-${hi}${detail:+; $detail}"
}
perf_row() {
  local metric=$1 measured=$2 tol=${3:-$PERF_TOL} detail=${4:-}
  is_num "$measured" && require_coverage performance "$metric"
  value_row performance "$metric" "$measured" "$tol" "${detail:+$detail; }${PERF_LOG:-}"
}
server_value_row() { # METRIC MEASURED TOL [DETAIL]
  is_num "$2" && require_coverage server-smoke "$1"
  value_row server-smoke "$@"
}

# Perplexity against the baseline, relative tolerance.
ppl_row() { # KEY ARM MEASURED
  local key=$1 arm=$2 measured=$3 metric="ppl:$1:$2"
  local rec bv bt bu bn d status pct
  if ! is_num "$measured" || ! awk -v v="$measured" 'BEGIN { exit !(v > 0) }'; then
    row model-correctness "$metric" "${measured:-none}" "" "$PPL_TOL" FAIL "could not parse a positive perplexity"
    return
  fi
  require_coverage model-correctness "$metric"
  rec=$(base_get model-correctness "$metric")
  if [ -z "$rec" ]; then
    row model-correctness "$metric" "$measured" "" "$PPL_TOL" SKIP "valid measurement, no baseline row"
    return
  fi
  IFS=$'\x1f' read -r bv bt bu bn <<< "$rec"
  bt=${bt:-$PPL_TOL}
  if ! is_num "$bv"; then
    row model-correctness "$metric" "$measured" "$bv" "$bt" SKIP "valid measurement, baseline row unseeded"
    return
  fi
  d=$(abs_diff "$measured" "$bv")
  status=$(awk -v d="$d" -v b="$bv" -v t="$bt" 'BEGIN { print (d <= b * t) ? "PASS" : "FAIL" }')
  pct=$(awk -v d="$d" -v b="$bv" 'BEGIN { printf "%.3f%%", 100 * d / b }')
  row model-correctness "$metric" "$measured" "$bv" "$bt" "$status" "delta $pct ($OUT/model-correctness/ppl-$key-$arm.txt)"
}

# Fixed-limit metric (KLD, same top p). CMP is "le" or "ge". The decision limit
# is shown in the baseline field; the historical observation stays in the note.
threshold_row() { # METRIC MEASURED LIMIT CMP [DETAIL]
  local metric=$1 measured=$2 limit=$3 cmp=$4 detail=${5:-}
  local rec bv bt bu bn status range_ok=1
  rec=$(base_get model-correctness "$metric")
  bv= bt= bu= bn=
  [ -n "$rec" ] && IFS=$'\x1f' read -r bv bt bu bn <<< "$rec"
  if ! is_num "$measured"; then
    status=FAIL
  else
    case "$metric" in
      kld:*) awk -v v="$measured" 'BEGIN { exit !(v >= 0) }' || range_ok=0 ;;
      topp:*) awk -v v="$measured" 'BEGIN { exit !(v >= 0 && v <= 100) }' || range_ok=0 ;;
    esac
    if [ "$range_ok" = 0 ]; then
      status=FAIL
    elif [ "$cmp" = le ]; then
      if num_le "$measured" "$limit"; then status=PASS; else status=FAIL; fi
    else
      if num_ge "$measured" "$limit"; then status=PASS; else status=FAIL; fi
    fi
  fi
  local obs="${bn:+; observed $bv${bu:+ $bu} ($bn)}"
  row model-correctness "$metric" "$measured" "$limit" "" "$status" \
    "${cmp} limit $limit${detail:+; $detail}${obs}"
}

# --- models -----------------------------------------------------------------
model_file() { awk -F'\t' -v k="$1" '$1 == k { print $3; exit }' "$SCRIPT_DIR/models.tsv"; }
model_path() { local f; f=$(model_file "$1"); [ -n "$f" ] && printf '%s\n' "$MODELS_DIR/$f"; }
model_present() { local p; p=$(model_path "$1"); [ -n "$p" ] && [ -f "$p" ]; }

# A missing required model means the mode cannot be certified at all.
model_required() {
  case "$1" in
    qwen3-4b-q4km) return 0 ;;
    gemma3-1b-q4km|llama31-8b-q4km) [ "$MODE" = full ] && return 0 ;;
  esac
  return 1
}

# PCI id (vendor:device) of the selected RADV Vulkan device, from the summary
# block for $IDX. vendorID/deviceID are what /sys/class/drm/card*/device/uevent
# reports as PCI_ID, so this identifies the card that owns the VRAM.
vk_pci_id() { # IDX
  vulkaninfo --summary 2>/dev/null | awk -v want="$1" '
    /^GPU[0-9]+:/ { line = $0; sub(/^GPU/, "", line); sub(/:.*/, "", line); cur = line }
    cur == want && /vendorID[[:space:]]*=/ { v = $NF }
    cur == want && /deviceID[[:space:]]*=/ { d = $NF }
    END { if (v != "" && d != "") print v ":" d }
  ' | tr 'A-Z' 'a-z' | sed 's/0x//g'
}

# VRAM of the DRM card that belongs to the selected RADV device (matched by
# PCI id, then by PCI slot), not of whichever card enumerates first.
vram_mib() {
  local vd u id slot f
  if [ -n "$VRAM_MIB_CACHE" ]; then printf '%s\n' "$VRAM_MIB_CACHE"; return 0; fi
  vd=$(vk_pci_id "$IDX")
  if [ -z "$vd" ]; then VRAM_MIB_CACHE=NA; echo NA; return 0; fi
  slot=
  for u in /sys/class/drm/card*/device/uevent; do
    [ -r "$u" ] || continue
    id=$(sed -n 's/^PCI_ID=//p' "$u" | tr 'A-Z' 'a-z')
    [ "$id" = "$vd" ] || continue
    slot=$(sed -n 's/^PCI_SLOT_NAME=//p' "$u")
    break
  done
  if [ -z "$slot" ]; then VRAM_MIB_CACHE=NA; echo NA; return 0; fi
  for u in /sys/class/drm/card*/device/uevent; do
    [ -r "$u" ] || continue
    grep -qx "PCI_SLOT_NAME=$slot" "$u" 2>/dev/null || continue
    f=$(dirname "$u")/mem_info_vram_total
    if [ -r "$f" ]; then
      VRAM_MIB_CACHE=$(( $(cat "$f") / 1024 / 1024 ))
      printf '%s\n' "$VRAM_MIB_CACHE"
      return 0
    fi
  done
  VRAM_MIB_CACHE=NA
  echo NA
}

# True when the model fits in 80% of VRAM. An unreadable VRAM total is not a
# yes: it returns 2 so a caller cannot silently certify a model as resident.
model_fits() {
  local p sz vram
  p=$(model_path "$1") || return 1
  sz=$(stat -c %s "$p" 2>/dev/null || echo 0)
  vram=$(vram_mib)
  case "$vram" in
    ''|NA|*[!0-9]*) return 2 ;;
  esac
  [ "$vram" -gt 0 ] || return 2
  [ "$sz" -le $(( vram * 1024 * 1024 * 80 / 100 )) ]
}

# --- heat / clock log (same sources as bench.sh) -----------------------------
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

heat_logger() { # FILE
  local file=$1 t0 t c g m s
  printf 't_s,cpu_c,gpu_c,cpu_mhz,sclk\n' > "$file"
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
    printf '%s,%s,%s,%s,%s\n' "$t" "$c" "$g" "$m" "$s" >> "$file"
    sleep 1
  done
}

start_heat() { heat_logger "$1" & LOG_PID=$!; CLEANUP_PIDS+=("$LOG_PID"); }
stop_heat() {
  if [ -n "${LOG_PID:-}" ]; then
    stop_pid "$LOG_PID"
    forget_pid "$LOG_PID"
    LOG_PID=
  fi
}

heat_summary() { # FILE
  awk -F, 'NR > 1 && $1 >= 5 {
      n++
      if ($2 != "NA") { c += $2; nc++; if ($2 > mc) mc = $2 }
      if ($3 != "NA") { g += $3; ng++; if ($3 > mg) mg = $3 }
      if ($5 != "NA") { s = $5; sub(/Mhz/, "", s); k += s; ns++ }
    }
    END {
      if (!n) { printf "no heat samples"; exit }
      printf "cpu mean %s C, gpu mean %s C, sclk mean %s MHz",
        (nc ? sprintf("%.1f", c / nc) : "NA"),
        (ng ? sprintf("%.1f", g / ng) : "NA"),
        (ns ? sprintf("%.0f", k / ns) : "NA")
    }' "$1"
}

# Run one timed performance command with a 1 Hz heat log beside it.
run_perf() { # TAG TIMEOUT CMD...
  local tag=$1 t=$2
  shift 2
  local heat="$OUT/performance/heat-$tag.csv" rc=0
  PERF_LOG="$OUT/performance/$tag.txt"
  start_heat "$heat"
  timeout -k 30 "$t" "$@" > "$OUT/performance/$tag.txt" 2>&1 || rc=$?
  stop_heat
  HEAT_SUMMARY=$(heat_summary "$heat")
  return $rc
}

# N and M from the last "load_tensors: offloaded N/M layers to GPU" line.
# Prints "N M" (nothing when the line is absent or malformed). grep -o leaves
# "load_tensors: offloaded 37/37 layers to GPU", so the counts are field 3.
offload_counts() { # FILE
  grep -oE 'load_tensors: offloaded [0-9]+/[0-9]+ layers to GPU' "$1" 2>/dev/null | tail -1 \
    | awk '{ split($3, a, "/"); if (a[1] ~ /^[0-9]+$/ && a[2] ~ /^[0-9]+$/) print a[1], a[2] }'
}

# Positive evidence that a run used the selected Radeon: the loader's
# selected-device line (not any RADV mention) and a positive offloaded-layer
# count. A CPU fallback would print neither. With FULL_OFFLOAD=1 (an unsplit
# arm) every layer must be on the GPU (N/N), not merely some of them.
device_evidence() { # FILE [FULL_OFFLOAD(0|1)]
  local f=$1 full=${2:-0} n= m=
  grep -qE 'llama_prepare_model_devices: using device .*RADV' "$f" 2>/dev/null || return 1
  [ -z "$DEV" ] || grep -qF "$DEV" "$f" 2>/dev/null || return 1
  read -r n m < <(offload_counts "$f")
  [ -n "$n" ] && [ "$n" -gt 0 ] || return 1
  if [ "$full" = 1 ]; then
    [ "$n" = "$m" ] || return 1
  fi
  return 0
}

# The split loader's own line is "load_tensors_split: split N weights, ...".
# The full prefix matters: a diagnostic that merely mentions "split N weights"
# must not count as the loader having engaged. The last such line wins.
split_weights_of() { # FILE -> N (0 when absent)
  local v
  v=$(grep -oE 'load_tensors_split: split [0-9]+ weights' "$1" 2>/dev/null \
    | tail -1 | grep -oE '[0-9]+' || true)
  printf '%s\n' "${v:-0}"
}

split_evidence() { # FILE
  local n
  n=$(split_weights_of "$1")
  is_num "$n" && [ "$n" -gt 0 ]
}

# Verify BUILD-ID against the build it describes. install.sh records one
# "<path> <sha256>" line per executable and per regular *.so* file, and one
# "link <path> -> <target>" line per symlink, with paths relative to the build
# root (the parent of BIN_DIR). This function checks both directions: every
# recorded digest/link matches its file, and every executable the gate runs and
# every *.so* file in bin and lib is recorded. A missing file, a mismatch, a
# symlink whose target changed, or an unlisted build product is a FAIL.
verify_build_digests() { # BUILD_ID_FILE
  local build_id=$1 root rroot a b c d path sha got n=0 bad=0 f t
  root=$(dirname "$BIN_DIR")
  local -A want=() links=()
  while read -r a b c d; do
    case "$a" in
      ''|tree|date|config) continue ;;
      link)
        # link <path> -> <target>
        if [ -z "$b" ] || [ "$c" != "->" ] || [ -z "$d" ]; then
          row environment build-link "malformed" "" "" FAIL "malformed link line in BUILD-ID: $a $b $c $d"
          bad=1
          continue
        fi
        links[$b]=$d
        ;;
      *)
        path=$a; sha=$b
        if [ -z "$sha" ]; then
          row environment "build-digest:$path" "empty" "" "" FAIL "BUILD-ID has an empty digest for $path"
          bad=1
          continue
        fi
        want[$path]=$sha
        ;;
    esac
  done < "$build_id"

  # 1. Every recorded digest matches the file it names.
  if [ "${#want[@]}" -gt 0 ]; then
  for path in "${!want[@]}"; do
    n=$((n + 1))
    if [ ! -f "$root/$path" ]; then
      row environment "build-digest:$path" "missing" "${want[$path]}" "" FAIL "BUILD-ID lists $path but $root/$path does not exist"
      bad=1
      continue
    fi
    got=$(sha256sum "$root/$path" | awk '{print $1}')
    if [ "$got" != "${want[$path]}" ]; then
      row environment "build-digest:$path" "$got" "${want[$path]}" "" FAIL "$root/$path sha256 does not match BUILD-ID (binary replaced?)"
      bad=1
    fi
  done
  fi

  # 2. Every recorded link points exactly where BUILD-ID says (the target may
  #    live outside bin and lib; it is resolved from the link's directory).
  if [ "${#links[@]}" -gt 0 ]; then
  for path in "${!links[@]}"; do
    n=$((n + 1))
    if [ ! -L "$root/$path" ]; then
      row environment "build-link:$path" "not-a-symlink" "${links[$path]}" "" FAIL "BUILD-ID records a link at $path but it is not a symlink"
      bad=1
      continue
    fi
    got=$(readlink "$root/$path")
    if [ "$got" != "${links[$path]}" ]; then
      row environment "build-link:$path" "$got" "${links[$path]}" "" FAIL "$root/$path -> $got, BUILD-ID records ${links[$path]}"
      bad=1
      continue
    fi
    # The target's bytes are only covered by a digest inside the build root: a
    # link leaving it could change behind the same link text.
    # The final target must be a regular file inside the root that BUILD-ID
    # records with a digest (checked in step 1), so its bytes are verified.
    got=$(readlink -f "$root/$path" || true)
    rroot=$(readlink -f "$root")
    case "$got" in
      "$rroot"/*)
        if [ ! -f "$got" ] || [ -L "$got" ] || [ -z "${want[${got#$rroot/}]:-}" ]; then
          row environment "build-link:$path" "${got#$rroot/}" "a recorded regular file" "" FAIL \
            "$root/$path resolves to a file BUILD-ID does not record with a digest"
          bad=1
        fi ;;
      *) row environment "build-link:$path" "${got:-unresolved}" "inside $root" "" FAIL "$root/$path resolves outside the build root"
         bad=1 ;;
    esac
  done
  fi

  # 3. Completeness: every executable the gate runs, and every *.so* in bin/lib,
  #    must be recorded (as a digest or a link).
  for t in "${GATE_BINS[@]}"; do
    if [ ! -e "$root/bin/$t" ] && [ ! -L "$root/bin/$t" ]; then
      identity_row "build-digest:bin/$t" "missing" "" "the gate runs bin/$t but the build has no such file"
      bad=1
    elif [ -L "$root/bin/$t" ]; then
      if [ -z "${links[bin/$t]:-}" ]; then
        identity_row "build-link:bin/$t" "unlisted" "$(readlink "$root/bin/$t")" "BUILD-ID does not record the symlink bin/$t"
        bad=1
      fi
    elif [ -z "${want[bin/$t]:-}" ]; then
      identity_row "build-digest:bin/$t" "unlisted" "" "BUILD-ID does not list bin/$t, which the gate runs"
      bad=1
    fi
  done
  # Any other executable in bin (llama-cli when it is built) must be recorded too.
  for f in "$root"/bin/*; do
    case "$f" in *.so*|*/BUILD-ID) continue ;; esac
    path=${f#$root/}
    if [ -L "$f" ]; then
      [ -n "${links[$path]:-}" ] || { identity_row "build-link:$path" "unlisted" "$(readlink "$f")" "BUILD-ID does not record the symlink $path"; bad=1; }
    elif [ -f "$f" ] && [ -x "$f" ] && [ -z "${want[$path]:-}" ]; then
      identity_row "build-digest:$path" "unlisted" "" "BUILD-ID does not list the executable $path"
      bad=1
    fi
  done
  for f in "$root"/bin/*.so* "$root"/lib/*.so*; do
    if [ -L "$f" ]; then
      path=${f#$root/}
      if [ -z "${links[$path]:-}" ]; then
        identity_row "build-link:$path" "unlisted" "$(readlink "$f")" "BUILD-ID does not record the symlink $path"
        bad=1
      fi
    elif [ -f "$f" ]; then
      path=${f#$root/}
      if [ -z "${want[$path]:-}" ]; then
        identity_row "build-digest:$path" "unlisted" "" "BUILD-ID does not list the library $path"
        bad=1
      fi
    fi
  done

  if [ "$n" -eq 0 ]; then
    row environment build-digests "none" "" "" FAIL "BUILD-ID records no file digests"
    bad=1
  elif [ "$bad" -eq 0 ]; then
    row environment build-digests "$n entries" "" "" PASS "every BUILD-ID digest and link matches, and every build file is listed"
  fi
  return "$bad"
}

# Run a producer, then require a clean exit and device (and split) evidence.
perf_producer() { # TAG TIMEOUT SPLIT(0|1) CMD...
  local tag=$1 t=$2 split=$3 rc
  shift 3
  run_perf "$tag" "$t" "$@"
  rc=$?
  if [ "$rc" -ne 0 ]; then PRODUCER_ERR="exit $rc"; return 1; fi
  if [ "$split" = 1 ]; then
    if ! device_evidence "$PERF_LOG"; then PRODUCER_ERR="no RADV device line"; return 1; fi
  else
    if ! device_evidence "$PERF_LOG" 1; then PRODUCER_ERR="no RADV device line or layers not fully offloaded (N/N)"; return 1; fi
  fi
  if [ "$split" = 1 ]; then
    split_evidence "$PERF_LOG" || { PRODUCER_ERR="split did not engage"; return 1; }
  else
    split_evidence "$PERF_LOG" && { PRODUCER_ERR="unsplit arm engaged the split"; return 1; }
  fi
  PRODUCER_ERR=
  return 0
}

cooldown() {
  [ "${COOLDOWN:-0}" -gt 0 ] || return 0
  echo "cooldown ${COOLDOWN}s"
  sleep "$COOLDOWN"
}

# Expected model-name pattern (lowercase) for a models.tsv key.
bench_model_re() {
  case "$1" in
    qwen3-4b-q4km) echo 'qwen3.*4b' ;;
    qwen3-8b-q4km) echo 'qwen3.*8b' ;;
    gemma3-1b-q4km) echo 'gemma.*1b' ;;
    llama31-8b-q4km) echo 'llama.*8b' ;;   # llama-bench prints "llama 8B Q4_K - Medium", no version
    *) echo '' ;;
  esac
}

# llama-bench: exactly one Vulkan row for this model and test, full mean field.
bench_val() { # FILE TEST [MODEL_RE]
  awk -F'|' -v t="$2" -v mre="$3" '
    /^\|/ {
      model = $2; backend = $5; test = $7; rate = $8
      gsub(/^ +| +$/, "", model); gsub(/^ +| +$/, "", backend); gsub(/^ +| +$/, "", test)
      if (backend == "Vulkan" && test == t && (mre == "" || tolower(model) ~ mre)) {
        n++
        gsub(/^ +| +$/, "", rate)
        sub(/ .*/, "", rate)
        v = rate
      }
    }
    END {
      if (n != 1 || v !~ /^[0-9]+(\.[0-9]+)?$/ || v + 0 <= 0) { print "NA"; exit }
      print v
    }
  ' "$1" 2>/dev/null
}

# llama-batched-bench: exactly one row for this (PP=128, TG=64, B) key.
batch_val() { # FILE B
  awk -F'|' -v b="$2" '
    /^\|/ {
      pp = $2; tg = $3; bb = $4
      gsub(/ /, "", pp); gsub(/ /, "", tg); gsub(/ /, "", bb)
      if (pp == "128" && tg == "64" && bb == b) {
        n++
        v = $(NF-3); gsub(/ /, "", v)
      }
    }
    END {
      if (n != 1 || v !~ /^[0-9]+(\.[0-9]+)?$/ || v + 0 <= 0) { print "NA"; exit }
      print v
    }
  ' "$1" 2>/dev/null
}

# --- environment ------------------------------------------------------------
check_environment() {
  note "environment"
  local d="$OUT/environment"
  mkdir -p "$d" || cannot_run "cannot create $d"
  local rc=0 fails_before=${COUNTS[FAIL]:-0}
  local -a pf_args=()
  [ "$ALLOW_BATTERY" = 1 ] && pf_args+=(--allow-battery)
  [ "$ALLOW_ASPM" = 1 ] && pf_args+=(--allow-aspm-powersave)
  timeout -k 10 "$T_ENV" bash "$SCRIPT_DIR/preflight.sh" ${pf_args[@]+"${pf_args[@]}"} > "$d/preflight.txt" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    row environment preflight "exit $rc" "" "" FAIL "preflight.sh failed; see $d/preflight.txt"
    cannot_run "preflight.sh exited $rc; see $d/preflight.txt"
  fi
  IDX=$(timeout -k 10 "$T_ENV" bash "$SCRIPT_DIR/preflight.sh" --device-only 2>/dev/null) || IDX=
  is_num "$IDX" || cannot_run "preflight.sh --device-only found no RADV device"
  export GGML_VK_VISIBLE_DEVICES=$IDX

  # An unreadable VRAM total cannot decide whether a model fits, so it cannot
  # certify a run: FAIL instead of the old "assume it fits".
  local vram
  vram=$(vram_mib)
  case "$vram" in
    ''|NA|*[!0-9]*) cannot_run "VRAM total is unreadable on the selected device" ;;
  esac
  [ "$vram" -gt 0 ] || cannot_run "VRAM total is unreadable on the selected device"

  local dev power gov aspm pcie mesa kernel ver patches src_dir
  local build_id manifest_tree build_tree build_server_sha build_digests
  dev=$(sed -n 's/^  device: //p' "$d/preflight.txt" | head -1)
  dev=$(printf '%s' "$dev" | sed 's/[[:space:]]*$//')
  DEV=$dev
  power=$(sed -n 's/^  power: \([^ ]*\).*/\1/p' "$d/preflight.txt" | head -1)
  gov=$(sed -n 's/^  CPU governor: //p' "$d/preflight.txt" | head -1)
  aspm=$(sed -n 's/^  PCIe ASPM policy: //p' "$d/preflight.txt" | head -1)
  pcie=$(sed -n 's/^  GPU PCIe link: //p' "$d/preflight.txt" | head -1)

  # Mesa version: the driverInfo line of the selected RADV device, not GPU0.
  mesa=$(timeout -k 10 "$T_ENV" vulkaninfo --summary 2>/dev/null | awk -v want="$IDX" '
    /^GPU[0-9]+:/ { line = $0; sub(/^GPU/, "", line); sub(/:.*/, "", line); idx = line }
    idx == want && /driverInfo[[:space:]]*=/ { sub(/^[^=]*=[[:space:]]*/, ""); print; exit }
  ')
  kernel=$(uname -r)

  ver=NA
  local vb
  for vb in llama-server llama-bench test-backend-ops; do
    if [ -x "$BIN_DIR/$vb" ]; then
      ver=$(timeout -k 10 30 "$BIN_DIR/$vb" --version 2>&1 | head -2 | tr '\n' ' ' || true)
      [ -n "$ver" ] && break
    fi
  done

  patches=$(ls -1 "$PATCH_DIR" 2>/dev/null | tr '\n' ' ')
  src_dir=${LLAMA_SRC_DIR:-$(dirname "$BIN_DIR")/../src}
  if [ -d "$src_dir/.git" ]; then
    patches="$patches | git: $(git -C "$src_dir" log --oneline -8 2>/dev/null | tr '\n' '; ')"
  fi

  if [ -z "$dev" ]; then
    row environment device "Vulkan$IDX" "" "" FAIL "preflight did not report a device description"
  else
    row environment device "Vulkan$IDX" "" "" NOTE "$dev"
  fi
  if [ "$power" = AC ]; then
    row environment power AC "" "" PASS "AC power"
  elif [ "$power" = battery ]; then
    if [ "$ALLOW_BATTERY" = 1 ]; then
      row environment power battery "" "" WARN "on battery: numbers will be low"
    else
      row environment power battery "" "" FAIL "on battery: refusing to measure (use --allow-battery)"
      write_summary
      exit 2
    fi
  else
    row environment power "${power:-NA}" "" "" WARN "power state unavailable; not counted as AC"
  fi
  row environment governor "${gov:-NA}" "" "" NOTE ""
  row environment aspm "${aspm:-NA}" "" "" NOTE ""
  row environment pcie "${pcie:-NA}" "" "" NOTE ""
  row environment mesa "${mesa:-NA}" "" "" NOTE ""
  row environment kernel "$kernel" "" "" NOTE ""
  row environment llama_version "$ver" "" "" NOTE "$BIN_DIR"
  # The build's BUILD-ID (written by install.sh) must name the tree the patch
  # series in MANIFEST produces and the digest of every file the gate runs: a
  # patch changed or skipped after the build, or a replaced binary, shows up
  # here even when the binaries still run.
  build_id="$BIN_DIR/BUILD-ID"
  manifest_tree=$(awk '{ sub(/\r$/, "") } $1 == "tree" { print $2; exit }' "$PATCH_DIR/MANIFEST" 2>/dev/null)
  build_tree=
  build_server_sha=
  build_digests=0
  if [ -f "$build_id" ]; then
    build_tree=$(awk '$1 == "tree" { print $2; exit }' "$build_id" 2>/dev/null)
    build_server_sha=$(awk '$1 == "bin/llama-server" { print $2; exit }' "$build_id" 2>/dev/null)
    build_digests=$(awk '$1 !~ /^(tree|date|config|link)$/ && NF >= 2 { n++ } END { print n + 0 }' "$build_id")
  fi
  if [ -z "$build_tree" ]; then
    build_id_row "absent" "${manifest_tree:-none}" "no BUILD-ID in $BIN_DIR; cannot verify the patch tree (patches: $patches)"
  elif [ -z "$manifest_tree" ] || [ "$build_tree" != "$manifest_tree" ]; then
    build_id_row "$build_tree" "${manifest_tree:-none}" "BUILD-ID tree does not match patches-vulkan/MANIFEST"
  elif [ -z "$build_server_sha" ] || [ "$build_digests" -eq 0 ]; then
    build_id_row "$build_tree" "$manifest_tree" "BUILD-ID has no llama-server digest; cannot verify the binaries"
  else
    row environment build-tree "$build_tree" "$manifest_tree" "" PASS \
      "BUILD-ID tree matches patches-vulkan/MANIFEST"
    verify_build_digests "$build_id" || true
  fi

  # The baseline's tolerances belong to one series tree, model set and GPU.
  # A missing or different header means they were measured on something else.
  local want_models hdr_st
  want_models=$(printf '%s ' "${MODEL_KEYS[@]}"); want_models=${want_models% }
  if [ "$CANDIDATE" = 1 ] || [ "$UPDATE" = 1 ]; then hdr_st=NOTE; else hdr_st=FAIL; fi
  if [ "$(baseline_header series-tree)" != "${manifest_tree:-none}" ]; then
    row environment baseline-series-tree "$(baseline_header series-tree)" "${manifest_tree:-none}" "" "$hdr_st" \
      "gate-baseline.tsv header does not match this patch series (run --update-baseline)"
  fi
  if [ "$(baseline_header model-set)" != "$want_models" ]; then
    row environment baseline-model-set "$(baseline_header model-set)" "$want_models" "" "$hdr_st" \
      "gate-baseline.tsv header does not match this model set (run --update-baseline)"
  fi
  if [ "$(baseline_header gpu)" != "${DEV:-none}" ]; then
    row environment baseline-gpu "$(baseline_header gpu)" "${DEV:-none}" "" "$hdr_st" \
      "gate-baseline.tsv header does not match this GPU (run --update-baseline)"
  fi

  if [ "${COUNTS[FAIL]:-0}" -gt "$fails_before" ]; then
    mark_stage environment fail
  else
    mark_stage environment ok
  fi
}

# --- kernel correctness -----------------------------------------------------
# Parse the target Vulkan backend block. A PASS needs: the RADV device
# description, a non-skipped block, at least one executed case, a reconciled
# case count, a final backend summary and the expected process exit.
run_tbo() { # OUTDIR TBO TIMEOUT OP
  local d=$1 tbo=$2 t=$3 op=$4
  local name=${op:-full}
  local out="$d/tbo-$name.txt" plain="$d/tbo-$name.plain.txt"
  local rc=0
  # GGML_VK_VISIBLE_DEVICES is exported for the bench/model/server checks; it
  # renumbers the Vulkan devices, so test-backend-ops runs without it and uses
  # the RADV index preflight reported (as selftest.sh does).
  if [ -n "$op" ]; then
    timeout -k 30 "$t" env -u GGML_VK_VISIBLE_DEVICES "$tbo" test -b "Vulkan$IDX" -o "$op" > "$out" 2>&1 || rc=$?
  else
    timeout -k 30 "$t" env -u GGML_VK_VISIBLE_DEVICES "$tbo" test -b "Vulkan$IDX" > "$out" 2>&1 || rc=$?
  fi
  sed 's/\x1b\[[0-9;]*m//g' "$out" > "$plain"

  local block="$d/block-$name.txt"
  awk -v target="Vulkan$IDX" '
    /^Backend [0-9]+\/[0-9]+:/ {
      line = $0
      sub(/^Backend [0-9]+\/[0-9]+: /, "", line)
      inblk = (line == target)
      next
    }
    inblk { print }
  ' "$plain" > "$block"

  local devline skipped=0 ok=0 failc=0 executed=0 tests tpass ttotal
  local final_summary summary_ok=0
  devline=$(sed -n 's/^  Device description: //p' "$block" | head -1)
  devline=$(printf '%s' "$devline" | sed 's/[[:space:]]*$//')
  grep -q '^  Skipping' "$block" && skipped=1
  ok=$(grep -cE '\): OK[[:space:]]*$' "$block" || true)
  failc=$(grep -cE '\): FAIL[[:space:]]*$' "$block" || true)
  executed=$(( ok + failc ))
  tests=$(grep -oE '[0-9]+/[0-9]+ tests passed' "$block" | tail -1)
  tpass=${tests%%/*}
  ttotal=${tests#*/}
  ttotal=${ttotal%% *}
  final_summary=$(grep -oE '[0-9]+/[0-9]+ backends passed' "$plain" | tail -1)
  local bpass btotal
  if [ -n "$final_summary" ]; then
    bpass=${final_summary%%/*}
    btotal=${final_summary#*/}
    btotal=${btotal%% *}
    if [ "$bpass" = "$btotal" ] && [ "$bpass" -ge 1 ]; then summary_ok=1; fi
  fi

  # Full case identifiers, exact, from the target block only.
  local fails="$d/fail-$name.txt" passf="$d/pass-$name.txt"
  grep -E '\): FAIL[[:space:]]*$' "$block" \
    | grep -oE '[A-Z0-9_]+\([^()]*\): FAIL' | sed -E 's/: FAIL$//' | sort -u > "$fails" || true
  [ -f "$fails" ] || cannot_run "cannot write $fails"
  grep -E '\): OK[[:space:]]*$' "$block" \
    | grep -oE '[A-Z0-9_]+\([^()]*\): OK' | sed -E 's/: OK$//' | sort -u > "$passf" || true
  [ -f "$passf" ] || cannot_run "cannot write $passf"
  cat "$passf" >> "$d/passing-names.txt" || cannot_run "cannot append $d/passing-names.txt"

  local fname why known_n=0 new_fail=0
  while read -r fname; do
    [ -n "$fname" ] || continue
    echo "$fname" >> "$d/failing-names.txt"
    why=$(known_reason "$fname")
    if [ -n "$why" ]; then
      known_n=$(( known_n + 1 ))
      row kernel-correctness "fail:$fname" FAIL "" "" NOTE "known gfx802 failure: $why ($out)"
    else
      new_fail=$(( new_fail + 1 ))
      row kernel-correctness "fail:$fname" FAIL "" "" FAIL "new failure; see $out"
    fi
  done < "$fails"

  # Evidence checks, in order of what invalidates the run. A run with failures
  # is a NOTE only when every failed case is allowlisted by exact name, the
  # producer exited 1 and exactly one backend failed.
  local status reason bfail=0 backend_state=none
  [ -n "$final_summary" ] && bfail=$(( btotal - bpass ))
  grep -qE "^[[:space:]]*Backend Vulkan$IDX: OK" "$block" && backend_state=OK
  grep -qE "^[[:space:]]*Backend Vulkan$IDX: FAIL" "$block" && backend_state=FAIL
  if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
    status=FAIL; reason="timed out (exit $rc)"
  elif [ "$skipped" = 1 ]; then
    status=FAIL; reason="target backend was skipped"
  elif [ -z "$devline" ]; then
    status=FAIL; reason="no device description in the Vulkan$IDX block"
  elif [ -n "$DEV" ] && [ "$devline" != "$DEV" ]; then
    status=FAIL; reason="device '$devline' is not the selected Radeon '$DEV'"
  elif [ "$executed" -eq 0 ]; then
    status=FAIL; reason="no executed cases"
  elif [ -z "$tests" ] || [ "$ttotal" -eq 0 ]; then
    status=FAIL; reason="no test summary"
  elif [ "$ttotal" -ne "$executed" ] || [ "$tpass" -ne "$ok" ]; then
    status=FAIL; reason="case count not reconciled: summary $tests, executed $executed (ok $ok, fail $failc)"
  elif [ "$failc" -eq 0 ] && [ "$backend_state" != OK ]; then
    status=FAIL; reason="Backend Vulkan$IDX did not report OK"
  elif [ "$failc" -eq 0 ] && [ "$summary_ok" -ne 1 ]; then
    status=FAIL; reason="no reconciled final backend summary (${final_summary:-none})"
  elif [ "$failc" -eq 0 ] && [ "$rc" -ne 0 ]; then
    status=FAIL; reason="no failures reported but process exited $rc"
  elif [ "$failc" -gt 0 ] && [ "$new_fail" -eq 0 ] && [ "$known_n" -eq "$failc" ] \
       && [ "$rc" -eq 1 ] && [ "$backend_state" = FAIL ] && [ "$bfail" -eq 1 ]; then
    status=NOTE; reason="only listed known failures ($known_n/$failc reconciled, one backend failed)"
  elif [ "$failc" -gt 0 ]; then
    status=FAIL; reason="$new_fail new failure(s), known $known_n/$failc, backend failures $bfail, exit $rc"
  else
    status=PASS; reason="all cases executed and passed"
  fi
  row kernel-correctness "op:$name" "${tests:-none}" "" "" "$status" \
    "exit $rc, executed $executed, new fails $new_fail, known $known_n/$failc, ${reason} ($out)"

  # The backend row is the validated target verdict, never an independent check.
  case "$status" in
    PASS|NOTE)
      row kernel-correctness "backends:$name" "${final_summary:-none}" "" "" "$status" "$reason" ;;
    *)
      row kernel-correctness "backends:$name" "${final_summary:-none}" "" "" FAIL "backend summary missing or not reconciled; see $plain" ;;
  esac
  return 0
}

report_known_fails() { # OUTDIR
  local d=$1 tag name reason
  while IFS=$'\t' read -r tag name reason; do
    [ "$tag" = known_fail ] || continue
    [ -n "$name" ] || continue
    if ! grep -qxF "$name" "$d/failing-names.txt"; then
      if grep -qxF "$name" "$d/passing-names.txt"; then
        row kernel-correctness "known-fail:$name" PASS "" "" NOTE \
          "listed as a known failure but now passes: $reason"
      fi
    fi
  done < <(grep '^known_fail' "$BASELINE" 2>/dev/null || true)
}

check_kernel() {
  note "kernel correctness"
  local d="$OUT/kernel-correctness"
  mkdir -p "$d" || cannot_run "cannot create $d"
  local tbo="$BIN_DIR/test-backend-ops"
  [ -x "$tbo" ] || cannot_run "test-backend-ops not found at $tbo"
  : > "$d/failing-names.txt"
  : > "$d/passing-names.txt"
  if [ "$MODE" = quick ]; then
    local op
    for op in MUL_MAT MUL_MAT_ID ADD MUL SWIGLU GEGLU CONCAT CPY ROPE SOFT_MAX RMS_NORM FLASH_ATTN_EXT GET_ROWS SET_ROWS; do
      run_tbo "$d" "$tbo" "$T_TBO_QUICK" "$op"
    done
  else
    run_tbo "$d" "$tbo" "$T_TBO_FULL" ""
  fi
  report_known_fails "$d"
  mark_stage kernel ok
}

# --- model correctness ------------------------------------------------------
# Extract a complete numeric token and reject a truncated prefix (e.g. 0.0005junk).
ppl_of() {
  awk '
    function tok(re, s,   v, c) {
      if (!match(s, re)) return ""
      v = substr(s, RSTART, RLENGTH); sub(/.*[=:] */, "", v)
      c = substr(s, RSTART + RLENGTH, 1)
      if (c ~ /[A-Za-z0-9_.]/) return ""
      return v
    }
    # pass the patterns as strings: a /regex/ literal as a function argument is evaluated as a match
    # against $0 and passes 0 or 1, not the pattern (gate run 2026-12-06 parsed every perplexity as NA)
    /Final estimate: PPL = / { got = tok("Final estimate: PPL = [0-9]+(\\.[0-9]+)?", $0) }
    /Mean PPL\(Q\) *:/      { fall = tok("Mean PPL\\(Q\\) *: *[0-9]+(\\.[0-9]+)?", $0) }
    END { if (got != "") print got; else if (fall != "") print fall; else print "NA" }
  ' "$1"
}
kld_of() {
  awk '
    /Mean +KLD: */ {
      if (match($0, /Mean +KLD: *[0-9]+(\.[0-9]+)?/)) {
        v = substr($0, RSTART, RLENGTH); sub(/.*: */, "", v)
        c = substr($0, RSTART + RLENGTH, 1)
        if (c !~ /[A-Za-z0-9_.]/) { got = v }
      }
    }
    END { print (got != "" ? got : "NA") }
  ' "$1"
}
topp_of() {
  awk '
    /Same top p: */ {
      if (match($0, /Same top p: *[0-9]+(\.[0-9]+)?/)) {
        v = substr($0, RSTART, RLENGTH); sub(/.*: */, "", v)
        c = substr($0, RSTART + RLENGTH, 1)
        if (c !~ /[A-Za-z0-9_.]/) { got = v }
      }
    }
    END { print (got != "" ? got : "NA") }
  ' "$1"
}
nmse_of() {
  awk '
    function tok(re, s,   v, c) {
      if (!match(s, re)) return ""
      v = substr(s, RSTART, RLENGTH); sub(/.*NMSE= */, "", v)
      c = substr(s, RSTART + RLENGTH, 1)
      if (c ~ /[A-Za-z0-9_.]/) return ""
      return v
    }
    # Complete %.3e token only: a truncated prefix (NMSE=1.2e) is not a number.
    /NMSE=/ { got = tok("NMSE= *[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?", $0) }
    END { print (got != "" ? got : "NA") }
  ' "$1"
}
split_weights_row() { # KEY N
  local k=$1 n=$2
  if is_num "$n" && [ "$n" -gt 0 ]; then
    row model-correctness "split:$k" "$n" "" "" PASS "split engaged ($n weights on the GPU)"
  else
    row model-correctness "split:$k" "${n:-NA}" "" "" FAIL "split did not engage (no 'split N weights' with N > 0)"
  fi
}

# CPU-vs-Vulkan NMSE: not the 1e-6 same-backend mark (the CPU quantizes
# activations to 8 bits), so the limit is baseline value * (1 + tolerance), or
# NMSE_DEFAULT_LIMIT while the baseline row is unseeded.
nmse_arm_row() { # KEY ARM MEASURED LOG
  local k=$1 arm=$2 measured=$3 log=$4
  local metric="nmse:$k:$arm"
  local rec bv bt bu bn limit status detail
  is_num "$measured" && require_coverage model-correctness "$metric"
  rec=$(base_get model-correctness "$metric")
  bv= bt= bu= bn=
  [ -n "$rec" ] && IFS=$'\x1f' read -r bv bt bu bn <<< "$rec"
  if is_num "$bv"; then
    bt=${bt:-$NMSE_TOL}
    limit=$(awk -v b="$bv" -v t="$bt" 'BEGIN { printf "%.12g", b * (1 + t) }')
    detail="CPU vs Vulkan differs by design (the CPU quantizes activations to 8 bits); limit $limit = baseline $bv * (1 + $bt) ($log)"
  else
    limit=$NMSE_DEFAULT_LIMIT
    detail="CPU vs Vulkan differs by design (the CPU quantizes activations to 8 bits); baseline unseeded, default limit $limit ($log)"
  fi
  if ! is_num "$measured"; then
    status=FAIL
  elif num_le "$measured" "$limit"; then
    status=PASS
  else
    status=FAIL
  fi
  row model-correctness "$metric" "$measured" "$bv" "$bt" "$status" "$detail"
}

# llama-results --check exits 0 (NMSE <= 1e-6) or 1 (its own FAIL threshold);
# a crash also exits 1, so a parsed NMSE token is required before believing it.
# Returns 0 only when the device, arm and split verdict is clean for this
# invocation; a bad verdict also blocks baseline promotion of its NMSE rows.
results_evidence() { # LOG KEY ARM SPLIT
  local log=$1 k=$2 arm=$3 split=$4 ok=1
  if [ "$split" = 1 ]; then
    if ! device_evidence "$log"; then
      row model-correctness "device:$k:results-$arm" "no-device" "" "" FAIL "no selected Radeon device or positive offload; see $log"
      ok=0
    fi
  else
    if ! device_evidence "$log" 1; then
      row model-correctness "device:$k:results-$arm" "no-device" "" "" FAIL "no selected Radeon device or full (N/N) offload; see $log"
      ok=0
    fi
  fi
  if [ "$split" = 1 ]; then
    if ! split_evidence "$log"; then
      row model-correctness "arm:$k:results-$arm" "no-split" "" "" FAIL "split did not engage; see $log"
      ok=0
    fi
  else
    if split_evidence "$log"; then
      row model-correctness "arm:$k:results-$arm" "split" "" "" FAIL "unsplit arm engaged the split; see $log"
      ok=0
    fi
  fi
  if [ "$ok" != 1 ]; then
    mark_promote_bad "nmse:$k:$arm"
    mark_promote_bad "nmse-repeat:$k:$arm"
    return 1
  fi
  return 0
}

results_arm() { # KEY ARM LOG RC KIND(baseline|repeat) EVID(0|1)
  local k=$1 arm=$2 log=$3 rc=$4 kind=$5 evid=${6:-0} v metric
  if [ "$kind" = repeat ]; then metric="nmse-repeat:$k:$arm"; else metric="nmse:$k:$arm"; fi
  # A repeat must pass the tool's own 1e-6 check (exit 0); exit 1 means it did not.
  if [ "$kind" = repeat ]; then
    if [ "$rc" -ne 0 ]; then
      row model-correctness "$metric" "exit $rc" "" "" FAIL "repeat is not within the tool's 1e-6 check (exit must be 0); see $log"
      return
    fi
  elif [ "$rc" -ne 0 ] && [ "$rc" -ne 1 ]; then
    row model-correctness "$metric" "exit $rc" "" "" FAIL "llama-results did not finish; see $log"
    return
  fi
  if [ "$evid" != 1 ]; then
    row model-correctness "$metric" "no-evidence" "" "" FAIL "device/arm/split verdict failed; not scored; see $log"
    return
  fi
  v=$(nmse_of "$log")
  if ! is_num "$v"; then
    row model-correctness "$metric" "exit $rc" "" "" FAIL "no complete NMSE token; see $log"
    return
  fi
  if [ "$kind" = repeat ]; then
    threshold_row "nmse-repeat:$k:$arm" "$v" 1e-6 le "same-backend repeat (Radeon unsplit vs Radeon unsplit written in this run); determinism ($log)"
  else
    nmse_arm_row "$k" "$arm" "$v" "$log"
  fi
}

results_check_one() { # OUTDIR BIN KEY MODEL FITS
  local d=$1 res=$2 k=$3 m=$4 fits=$5
  local base="nmse:$k"
  if [ "$fits" != 1 ]; then
    row model-correctness "$base" "" "" "" SKIP "model does not fit in VRAM; logits need a fully resident model"
    return
  fi
  if [ ! -x "$res" ]; then
    if [ "$CANDIDATE" = 1 ]; then
      row model-correctness "$base" "" "" "" SKIP "llama-results not found at $res (add it to TARGETS in install.sh)"
    else
      row model-correctness "$base" "" "" "" FAIL "llama-results not found at $res (add it to TARGETS in install.sh)"
    fi
    return
  fi

  # 1. CPU reference: --device none -ngl 0 keeps every layer on the CPU.
  local cpu="$d/logits-cpu-$k.gguf" rc=0
  rm -f "$cpu"
  timeout -k 30 "$T_RESULTS" "$res" -m "$m" -p "$RESULTS_PROMPT" -o "$cpu" \
    --device none -ngl 0 -c 512 -t 4 > "$d/logits-cpu-$k.txt" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    row model-correctness "$base:cpu" "exit $rc" "" "" FAIL "CPU reference failed; see $d/logits-cpu-$k.txt"
    return
  fi
  if [ ! -s "$cpu" ]; then
    row model-correctness "$base:cpu" "empty" "" "" FAIL "CPU reference wrote no logits; see $d/logits-cpu-$k.txt"
    return
  fi
  row model-correctness "$base:cpu" "written" "" "" PASS "$(stat -c %s "$cpu") bytes; --device none -ngl 0"

  # 2a. Radeon unsplit writing its own logits: the same-backend repeat reference.
  local gpu1="$d/logits-gpu-$k-unsplit-write.gguf" wrote=0 evid
  rm -f "$gpu1"
  rc=0
  timeout -k 30 "$T_RESULTS" env -u LLAMA_WEIGHT_SPLIT "$res" -m "$m" -p "$RESULTS_PROMPT" \
    -o "$gpu1" -ngl 99 -c 512 -t 4 -lv 4 > "$d/logits-gpu-$k-unsplit-write.txt" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ] && [ -s "$gpu1" ]; then
    results_evidence "$d/logits-gpu-$k-unsplit-write.txt" "$k" unsplit 0 && wrote=1
  else
    row model-correctness "$base:unsplit-write" "exit $rc" "" "" FAIL \
      "Radeon unsplit logits run failed or wrote nothing; see $d/logits-gpu-$k-unsplit-write.txt"
  fi

  # 2b. Radeon unsplit against the CPU reference.
  rc=0
  timeout -k 30 "$T_RESULTS" env -u LLAMA_WEIGHT_SPLIT "$res" -m "$m" -p "$RESULTS_PROMPT" \
    -o "$cpu" --check -ngl 99 -c 512 -t 4 -lv 4 > "$d/logits-gpu-$k-unsplit.txt" 2>&1 || rc=$?
  evid=0
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 1 ]; then
    results_evidence "$d/logits-gpu-$k-unsplit.txt" "$k" unsplit 0 && evid=1
  fi
  results_arm "$k" unsplit "$d/logits-gpu-$k-unsplit.txt" "$rc" baseline "$evid"

  # 3. Same-backend repeat: unsplit against the file it wrote above, <= 1e-6.
  if [ "$wrote" = 1 ]; then
    rc=0
    timeout -k 30 "$T_RESULTS" env -u LLAMA_WEIGHT_SPLIT "$res" -m "$m" -p "$RESULTS_PROMPT" \
      -o "$gpu1" --check -ngl 99 -c 512 -t 4 -lv 4 > "$d/logits-gpu-$k-repeat.txt" 2>&1 || rc=$?
    evid=0
    if [ "$rc" -eq 0 ] || [ "$rc" -eq 1 ]; then
      results_evidence "$d/logits-gpu-$k-repeat.txt" "$k" unsplit 0 && evid=1
    fi
    results_arm "$k" unsplit "$d/logits-gpu-$k-repeat.txt" "$rc" repeat "$evid"
  else
    row model-correctness "nmse-repeat:$k:unsplit" "no-reference" "" "" FAIL \
      "no Radeon unsplit logits file to repeat against"
  fi

  # 2c. Radeon split against the CPU reference. --fit off: --fit refuses a split.
  rc=0
  LLAMA_WEIGHT_SPLIT=0.55 timeout -k 30 "$T_RESULTS" "$res" -m "$m" -p "$RESULTS_PROMPT" \
    -o "$cpu" --check --fit off -ngl 99 -c 512 -t 4 -lv 4 > "$d/logits-gpu-$k-split.txt" 2>&1 || rc=$?
  evid=0
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 1 ]; then
    results_evidence "$d/logits-gpu-$k-split.txt" "$k" split 1 && evid=1
  fi
  results_arm "$k" split "$d/logits-gpu-$k-split.txt" "$rc" baseline "$evid"

  rm -f "$cpu" "$gpu1"
}

model_check_one() { # OUTDIR PPL KEY MODEL FITS
  local d=$1 ppl=$2 k=$3 m=$4 fits=$5
  local rc=0 logits="$d/logits-$k.bin" unsplit_ok=0 unsplit_bad=0 split_bad=0

  # Unsplit perplexity (and the KL logits base) only for models that fit.
  if [ "$fits" = 1 ]; then
    rm -f "$logits"
    timeout -k 30 "$T_PPL" "$ppl" -m "$m" -f "$TEXT" -c 512 -b 512 -ngl 99 -t 4 \
      -lv 4 --kl-divergence-base "$logits" > "$d/ppl-$k-unsplit.txt" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then
      row model-correctness "ppl:$k:unsplit" "exit $rc" "" "$PPL_TOL" FAIL "llama-perplexity failed; see $d/ppl-$k-unsplit.txt"
    else
      if ! device_evidence "$d/ppl-$k-unsplit.txt" 1; then
        row model-correctness "device:$k:unsplit" "no-device" "" "" FAIL "no selected Radeon device or full (N/N) offload; see $d/ppl-$k-unsplit.txt"
        mark_promote_bad "ppl:$k:unsplit"
        mark_promote_bad "kld:$k"
        mark_promote_bad "topp:$k"
        unsplit_bad=1
      fi
      if split_evidence "$d/ppl-$k-unsplit.txt"; then
        row model-correctness "arm:$k:unsplit" "split" "" "" FAIL "unsplit arm engaged the split; see $d/ppl-$k-unsplit.txt"
        mark_promote_bad "ppl:$k:unsplit"
        mark_promote_bad "kld:$k"
        mark_promote_bad "topp:$k"
        unsplit_bad=1
      fi
      if [ "$unsplit_bad" = 1 ]; then
        row model-correctness "ppl:$k:unsplit" "not-promotable" "" "$PPL_TOL" FAIL "unsplit arm failed its device/arm evidence; see $d/ppl-$k-unsplit.txt"
      else
        ppl_row "$k" unsplit "$(ppl_of "$d/ppl-$k-unsplit.txt")"
      fi
      [ "$unsplit_bad" = 0 ] && [ -s "$logits" ] && unsplit_ok=1
    fi
  fi

  # Split run. Check the producer before parsing anything it wrote. KL needs the
  # unsplit logits base, so it is only launched after the unsplit run succeeded.
  rc=0
  if [ "$fits" = 1 ] && [ "$unsplit_ok" != 1 ]; then
    row model-correctness "kld:$k" "no-logits" "0.01" "" FAIL "no fresh non-empty logits from a successful unsplit run"
    row model-correctness "topp:$k" "no-logits" "97" "" FAIL "no fresh non-empty logits from a successful unsplit run"
    split_weights_row "$k" 0
  else
    if [ "$fits" = 1 ]; then
      LLAMA_WEIGHT_SPLIT=0.55 timeout -k 30 "$T_PPL" "$ppl" -m "$m" -f "$TEXT" -c 512 -b 512 -ngl 99 -t 4 \
        -lv 4 --fit off --kl-divergence-base "$logits" --kl-divergence > "$d/ppl-$k-split.txt" 2>&1 || rc=$?
    else
      LLAMA_WEIGHT_SPLIT=0.55 timeout -k 30 "$T_PPL" "$ppl" -m "$m" -f "$TEXT" -c 512 -b 512 -ngl 99 -t 4 \
        -lv 4 --fit off > "$d/ppl-$k-split.txt" 2>&1 || rc=$?
    fi
    if [ "$rc" -ne 0 ]; then
      row model-correctness "split-run:$k" "exit $rc" "" "" FAIL "split perplexity run failed; see $d/ppl-$k-split.txt"
      split_weights_row "$k" 0
      if [ "$fits" = 1 ]; then
        row model-correctness "kld:$k" "exit $rc" "0.01" "" FAIL "no KL output from a failed split run"
        row model-correctness "topp:$k" "exit $rc" "97" "" FAIL "no top-p output from a failed split run"
      else
        row model-correctness "ppl:$k:split" "exit $rc" "" "$PPL_TOL" FAIL "llama-perplexity failed"
      fi
    else
      if ! device_evidence "$d/ppl-$k-split.txt"; then
        row model-correctness "device:$k:split" "no-device" "" "" FAIL "no selected Radeon device or positive offload; see $d/ppl-$k-split.txt"
        mark_promote_bad "ppl:$k:split"
        mark_promote_bad "kld:$k"
        mark_promote_bad "topp:$k"
        split_bad=1
      fi
      local sw
      sw=$(split_weights_of "$d/ppl-$k-split.txt")
      split_weights_row "$k" "$sw"
      if ! is_num "$sw" || [ "$sw" -le 0 ]; then
        mark_promote_bad "ppl:$k:split"
        mark_promote_bad "kld:$k"
        mark_promote_bad "topp:$k"
        split_bad=1
      fi
      if [ "$fits" = 1 ]; then
        if [ "$split_bad" = 1 ]; then
          row model-correctness "kld:$k" "not-promotable" "0.01" "" FAIL "split arm failed its device/arm evidence; see $d/ppl-$k-split.txt"
          row model-correctness "topp:$k" "not-promotable" "97" "" FAIL "split arm failed its device/arm evidence; see $d/ppl-$k-split.txt"
        else
          threshold_row "kld:$k" "$(kld_of "$d/ppl-$k-split.txt")" 0.01 le "$d/ppl-$k-split.txt"
          threshold_row "topp:$k" "$(topp_of "$d/ppl-$k-split.txt")" 97 ge "$d/ppl-$k-split.txt"
        fi
      else
        if [ "$split_bad" = 1 ]; then
          row model-correctness "ppl:$k:split" "not-promotable" "" "$PPL_TOL" FAIL "split arm failed its device/arm evidence; see $d/ppl-$k-split.txt"
        else
          ppl_row "$k" split "$(ppl_of "$d/ppl-$k-split.txt")"
        fi
      fi
    fi
  fi
  rm -f "$logits"

  # --fit left on with the split: exit 1 with the terminal refusal, no abort/terminate.
  rc=0
  LLAMA_WEIGHT_SPLIT=0.55 timeout -k 30 "$T_FIT" "$ppl" -m "$m" -f "$TEXT" -c 512 -ngl 99 -t 4 \
    > "$d/fit-refusal-$k.txt" 2>&1 || rc=$?
  local msg term bad
  msg=$(grep -c 'LLAMA_WEIGHT_SPLIT is active' "$d/fit-refusal-$k.txt" 2>/dev/null || true); msg=${msg:-0}
  term=$(grep -cE 'common_init_: .*cannot plan the split GPU weights' "$d/fit-refusal-$k.txt" 2>/dev/null || true); term=${term:-0}
  bad=$(grep -ciE 'terminate|abort' "$d/fit-refusal-$k.txt" 2>/dev/null || true); bad=${bad:-0}
  if [ "$rc" = 1 ] && [ "$msg" -gt 0 ] && [ "$term" -gt 0 ] && [ "$bad" = 0 ]; then
    row model-correctness "fit-refusal:$k" "exit $rc" "" "" PASS "refused with the terminal init error, no abort/terminate"
  else
    row model-correctness "fit-refusal:$k" "exit $rc" "" "" FAIL \
      "want exit 1 with the terminal refusal and no abort (message $msg, terminal $term, abort $bad); see $d/fit-refusal-$k.txt"
  fi
}

check_models() {
  note "model correctness"
  local d="$OUT/model-correctness"
  mkdir -p "$d" || cannot_run "cannot create $d"
  local ppl="$BIN_DIR/llama-perplexity"
  [ -x "$ppl" ] || cannot_run "llama-perplexity not found at $ppl"
  local res="$BIN_DIR/llama-results"
  if [ ! -f "$TEXT" ]; then
    row model-correctness text MISSING "" "" FAIL "missing $TEXT"
    mark_stage model-correctness fail
    return
  fi
  if grep -q $'\r' "$TEXT"; then
    row model-correctness text CR "" "" FAIL "$TEXT contains CR; llama.cpp reads -f in text mode (use an LF file)"
    mark_stage model-correctness fail
    return
  fi
  local sha
  sha=$(sha256sum "$TEXT" 2>/dev/null | awk '{print $1}')
  if [ "$sha" != "$TEXT_SHA256" ]; then
    row model-correctness text_sha256 "${sha:-none}" "$TEXT_SHA256" "" FAIL "corpus drift: $TEXT is not the pinned text"
    mark_stage model-correctness fail
    return
  fi
  local k m fits
  for k in "${MODEL_KEYS[@]}"; do
    if ! model_present "$k"; then
      if model_required "$k"; then
        row model-correctness "model:$k" "" "" "" FAIL "required model not found in $MODELS_DIR"
        cannot_run "required model $k is missing"
      fi
      row model-correctness "model:$k" "" "" "" SKIP "optional model not found in $MODELS_DIR"
      continue
    fi
    m=$(model_path "$k")
    fits=0
    model_fits "$k" && fits=1
    model_check_one "$d" "$ppl" "$k" "$m" "$fits"
    results_check_one "$d" "$res" "$k" "$m" "$fits"
  done
  mark_stage model-correctness ok
}

# --- performance ------------------------------------------------------------
batched_rows() { # KEY ARM FILE
  local k=$1 arm=$2 file=$3 pos i tol
  local -a seqs=(1 2 4 8)
  for pos in 1 2 3 4; do
    i=${seqs[$(( pos - 1 ))]}
    tol=$PERF_TOL
    [ "$i" = 2 ] && tol=$PERF_TOL_BATCH2
    perf_row "batched:$k:stg:$i:$arm" "$(batch_val "$file" "$i")" "$tol" "$HEAT_SUMMARY"
  done
}
batched_fail_rows() { # KEY ARM TOL DETAIL
  local k=$1 arm=$2 tol=$3 detail=$4 pos i
  local -a seqs=(1 2 4 8)
  for pos in 1 2 3 4; do
    i=${seqs[$(( pos - 1 ))]}
    [ "$i" = 2 ] && tol=$PERF_TOL_BATCH2
    row performance "batched:$k:stg:$i:$arm" "$PRODUCER_ERR" "" "$tol" FAIL "$detail"
  done
}

perf_model() { # KEY MODEL FITS
  local k=$1 m=$2 fits=$3 d="$OUT/performance"
  local bench="$BIN_DIR/llama-bench" batched="$BIN_DIR/llama-batched-bench" tol

  if [ "$fits" = 1 ]; then
    cooldown
    if perf_producer "bench-$k-tg128-unsplit" "$T_BENCH" 0 env -u LLAMA_WEIGHT_SPLIT \
        "$bench" -v -m "$m" -ngl 99 -t 4 -p 0 -n 128 -r 3; then
      perf_row "bench:$k:tg128:unsplit" "$(bench_val "$d/bench-$k-tg128-unsplit.txt" tg128 "$(bench_model_re "$k")")" "$PERF_TOL" "$HEAT_SUMMARY"
    else
      row performance "bench:$k:tg128:unsplit" "$PRODUCER_ERR" "" "$PERF_TOL" FAIL "$PERF_LOG"
    fi
    cooldown
    if perf_producer "bench-$k-pp512-unsplit" "$T_BENCH" 0 env -u LLAMA_WEIGHT_SPLIT \
        "$bench" -v -m "$m" -ngl 99 -t 4 -p 512 -n 0 -r 3; then
      perf_row "bench:$k:pp512:unsplit" "$(bench_val "$d/bench-$k-pp512-unsplit.txt" pp512 "$(bench_model_re "$k")")" "$PERF_TOL" "$HEAT_SUMMARY"
    else
      row performance "bench:$k:pp512:unsplit" "$PRODUCER_ERR" "" "$PERF_TOL" FAIL "$PERF_LOG"
    fi
  fi

  cooldown
  if perf_producer "bench-$k-tg128-split" "$T_BENCH" 1 env LLAMA_WEIGHT_SPLIT=0.55 \
      "$bench" -v -m "$m" -ngl 99 -t 4 -p 0 -n 128 -r 3; then
    perf_row "bench:$k:tg128:split" "$(bench_val "$d/bench-$k-tg128-split.txt" tg128 "$(bench_model_re "$k")")" "$PERF_TOL" "$HEAT_SUMMARY"
  else
    row performance "bench:$k:tg128:split" "$PRODUCER_ERR" "" "$PERF_TOL" FAIL "$PERF_LOG"
  fi
  cooldown
  if perf_producer "bench-$k-pp512-split" "$T_BENCH" 1 env LLAMA_WEIGHT_SPLIT=0.55 \
      "$bench" -v -m "$m" -ngl 99 -t 4 -p 512 -n 0 -r 3; then
    perf_row "bench:$k:pp512:split" "$(bench_val "$d/bench-$k-pp512-split.txt" pp512 "$(bench_model_re "$k")")" "$PERF_TOL" "$HEAT_SUMMARY"
  else
    row performance "bench:$k:pp512:split" "$PRODUCER_ERR" "" "$PERF_TOL" FAIL "$PERF_LOG"
  fi

  if [ "$fits" = 1 ]; then
    cooldown
    if perf_producer "batch-$k-unsplit" "$T_BATCH" 0 env -u LLAMA_WEIGHT_SPLIT \
        "$batched" -lv 4 -m "$m" -ngl 99 -t 4 -c 4096 -npp 128 -ntg 64 -npl 1,2,4,8 --fit off; then
      batched_rows "$k" unsplit "$d/batch-$k-unsplit.txt"
    else
      batched_fail_rows "$k" unsplit "$PERF_TOL" "$PRODUCER_ERR; $PERF_LOG"
    fi
  fi
  cooldown
  if perf_producer "batch-$k-split" "$T_BATCH" 1 env LLAMA_WEIGHT_SPLIT=0.55 \
      "$batched" -lv 4 -m "$m" -ngl 99 -t 4 -c 4096 -npp 128 -ntg 64 -npl 1,2,4,8 --fit off; then
    batched_rows "$k" split "$d/batch-$k-split.txt"
  else
    batched_fail_rows "$k" split "$PERF_TOL" "$PRODUCER_ERR; $PERF_LOG"
  fi
}

check_perf() {
  note "performance"
  local d="$OUT/performance"
  mkdir -p "$d" || cannot_run "cannot create $d"
  [ -x "$BIN_DIR/llama-bench" ] || cannot_run "llama-bench not found in $BIN_DIR"
  [ -x "$BIN_DIR/llama-batched-bench" ] || cannot_run "llama-batched-bench not found in $BIN_DIR"
  local -a keys=()
  if [ "$MODE" = quick ]; then keys=("$PERF_QUICK_KEY"); else keys=("${MODEL_KEYS[@]}"); fi
  local k fits
  for k in "${keys[@]}"; do
    if ! model_present "$k"; then
      if model_required "$k"; then
        row performance "model:$k" "" "" "" FAIL "required model not found in $MODELS_DIR"
        cannot_run "required model $k is missing"
      fi
      row performance "model:$k" "" "" "" SKIP "optional model not found in $MODELS_DIR"
      continue
    fi
    fits=0
    model_fits "$k" && fits=1
    perf_model "$k" "$(model_path "$k")" "$fits"
  done
  if [ "$MODE" = full ]; then
    for k in "${EIGHTB_KEYS[@]}"; do
      if ! model_present "$k"; then
        row performance "bench:$k:tg64:split" "" "" "$PERF_TOL" SKIP "optional 8B model not found in $MODELS_DIR"
        continue
      fi
      cooldown
      if perf_producer "bench-$k-tg64-split" "$T_BENCH" 1 env LLAMA_WEIGHT_SPLIT=0.55 \
          "$BIN_DIR/llama-bench" -v -m "$(model_path "$k")" -ngl 99 -t 4 -p 0 -n 64 -r 1; then
        perf_row "bench:$k:tg64:split" "$(bench_val "$d/bench-$k-tg64-split.txt" tg64 "$(bench_model_re "$k")")" "$PERF_TOL" "$HEAT_SUMMARY"
      else
        row performance "bench:$k:tg64:split" "$PRODUCER_ERR" "" "$PERF_TOL" FAIL "$PERF_LOG"
      fi
    done
  fi
  mark_stage performance ok
}

# --- server smoke -----------------------------------------------------------
server_req() { # PORT PROMPT N_PREDICT OUTFILE -> curl status
  local port=$1 prompt=$2 n=$3 out=$4
  curl -sS --fail --max-time "$T_SERVER_REQ" "http://127.0.0.1:$port/completion" \
    -H 'Content-Type: application/json' \
    -d "{\"prompt\":\"$prompt\",\"n_predict\":$n,\"temperature\":0,\"cache_prompt\":false}" > "$out"
}

server_parse() { # JSONFILE -> "tps TAB n TAB text|empty|bad-json"
  python3 - "$1" <<'PY'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception:
    print("0\t0\tbad-json")
    raise SystemExit
t = r.get("timings", {}) or {}
content = r.get("content", "") or ""
print("%.4f\t%d\t%s" % (float(t.get("predicted_per_second", 0.0)),
                       int(t.get("predicted_n", 0)),
                       "text" if content.strip() else "empty"))
PY
}

port_owner_pid() { # PORT
  local port=$1
  if command -v ss >/dev/null 2>&1; then
    ss -ltnp "sport = :$port" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2
  elif command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"$port" -sTCP:LISTEN -t 2>/dev/null | head -1
  fi
}

check_server() {
  note "server smoke"
  local d="$OUT/server-smoke"
  mkdir -p "$d" || cannot_run "cannot create $d"
  local server="$BIN_DIR/llama-server"
  [ -x "$server" ] || cannot_run "llama-server not found at $server"
  command -v ss >/dev/null 2>&1 || command -v lsof >/dev/null 2>&1 \
    || cannot_run "neither ss nor lsof found (needed to verify the server owns its port)"
  local k=$PERF_QUICK_KEY
  if ! model_present "$k"; then
    row server-smoke "model:$k" "" "" "" FAIL "required model not found in $MODELS_DIR"
    cannot_run "required model $k is missing"
  fi
  local m port url prompt owner
  m=$(model_path "$k")
  port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); p=s.getsockname()[1]; s.close(); print(p)' 2>/dev/null || true)
  [ -n "$port" ] || port=$(( 8092 + RANDOM % 100 ))
  url="http://127.0.0.1:$port"
  prompt="Write a short Python function that checks whether a number is prime, with a docstring."

  "$server" -m "$m" -ngl 99 -t 4 -c 8192 -np 4 -lv 4 --host 127.0.0.1 --port "$port" > "$d/server.txt" 2>&1 &
  local spid=$!
  CLEANUP_PIDS+=("$spid")
  local ready=0 deadline
  deadline=$(( $(date +%s) + T_SERVER_START ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    kill -0 "$spid" 2>/dev/null || break
    if curl -fsS --max-time 2 "$url/health" >/dev/null 2>&1; then
      owner=$(port_owner_pid "$port")
      if [ "$owner" = "$spid" ]; then ready=1; break; fi
    fi
    sleep 1
  done
  if [ "$ready" != 1 ]; then
    owner=$(port_owner_pid "$port")
    row server-smoke startup FAIL "" "" FAIL \
      "server not ready and owning port $port in ${T_SERVER_START}s (listener pid ${owner:-none}, child $spid); see $d/server.txt"
    stop_pid "$spid"
    forget_pid "$spid"
    mark_stage server-smoke fail
    return
  fi

  # The server's own loader record must show the selected Radeon and a positive
  # offload before any request is graded: a CPU fallback would answer the same.
  if ! device_evidence "$d/server.txt" 1; then
    row server-smoke "device:$k" "no-device" "" "" FAIL \
      "server log lacks the selected Radeon device line or full (N/N) offload; see $d/server.txt"
    stop_pid "$spid"
    forget_pid "$spid"
    mark_stage server-smoke fail
    return
  fi

  local tps n txt src=0
  server_req "$port" "$prompt" "$SERVER_TOKENS" "$d/single.json" || src=$?
  IFS=$'\t' read -r tps n txt < <(server_parse "$d/single.json")
  if [ "$src" -eq 0 ] && [ "$txt" = text ] && [ "${n:-0}" -gt 0 ] && is_pos "$tps"; then
    row server-smoke "single:$k" "$tps" "" "" PASS "$n tokens"
  else
    row server-smoke "single:$k" "${tps:-0}" "" "" FAIL \
      "curl exit $src, $txt, ${n:-0} tokens; see $d/single.json"
  fi

  local t0 t1 dt total=0 allok=1 agg p rc i prc
  local -a pids=()
  local -a rcs=()
  t0=$(date +%s.%N)
  for i in 1 2 3 4; do
    server_req "$port" "$prompt" "$SERVER_TOKENS" "$d/par-$i.json" &
    p=$!
    pids+=("$p")
    CLEANUP_PIDS+=("$p")
  done
  for p in "${pids[@]}"; do
    rc=0
    wait "$p" || rc=$?
    rcs+=("$rc")
    forget_pid "$p"
    [ "$rc" -eq 0 ] || allok=0
  done
  t1=$(date +%s.%N)
  dt=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')
  for i in 1 2 3 4; do
    prc=${rcs[$(( i - 1 ))]}
    IFS=$'\t' read -r tps n txt < <(server_parse "$d/par-$i.json")
    total=$(( total + n ))
    if [ "$prc" -ne 0 ] || [ "$txt" != text ] || [ "${n:-0}" -le 0 ] || ! is_pos "$tps"; then
      allok=0
      row server-smoke "par:$i:$k" "${tps:-0}" "" "" FAIL \
        "curl exit $prc, $txt, ${n:-0} tokens; see $d/par-$i.json"
    else
      row server-smoke "par:$i:$k" "$tps" "" "" PASS "$n tokens"
    fi
  done
  agg=$(awk -v t="$total" -v s="$dt" 'BEGIN { if (s > 0) printf "%.2f", t / s; else print 0 }')
  if [ "$allok" = 0 ]; then
    row server-smoke "aggregate:$k" "$agg" "" "$SERVER_TOL" FAIL \
      "a concurrent request failed; aggregate is not a valid measurement ($total tokens in ${dt}s)"
  else
    server_value_row "aggregate:$k" "$agg" "$SERVER_TOL" "$total tokens in ${dt}s; $d/par-*.json"
  fi

  stop_pid "$spid"
  forget_pid "$spid"
  mark_stage server-smoke ok
}

# --- serving patches (0011, 0014, 0015) --------------------------------------
# The production batch-4b server (its own profile arguments, plus --metrics) under
# `workload.py --check-serving`: 503 + Retry-After when overloaded (0011), at most
# one long prefill (0014), a short request ahead of a long prefill (0015). Audit
# item 2.12: before this, the gate never exercised the serving patches.
check_serving() {
  note "serving patches"
  local d="$OUT/serving"
  mkdir -p "$d" || cannot_run "cannot create $d"
  local server="$BIN_DIR/llama-server" conf="$SCRIPT_DIR/profiles/batch-4b.conf"
  [ -x "$server" ] || cannot_run "llama-server not found at $server"
  [ -f "$conf" ] || cannot_run "serving profile $conf not found"
  local k=$PERF_QUICK_KEY
  if ! model_present "$k"; then
    row serving "model:$k" "" "" "" FAIL "required model not found in $MODELS_DIR"
    mark_stage serving fail
    return
  fi
  # The profile's own sizes and arguments, read in a subshell (it sets MODEL from $HOME).
  local ctx np
  local -a extra=()
  ctx=$(bash -c 'source "$1" >/dev/null 2>&1; echo "${CTX:-}"' _ "$conf")
  np=$(bash -c 'source "$1" >/dev/null 2>&1; echo "${NP:-}"' _ "$conf")
  mapfile -t extra < <(bash -c 'source "$1" >/dev/null 2>&1; printf "%s\n" "${EXTRA_ARGS[@]}"' _ "$conf")
  if ! is_num "$ctx" || ! is_num "$np" || [ "${#extra[@]}" -eq 0 ]; then
    row serving profile "unreadable" "" "" FAIL "cannot read CTX/NP/EXTRA_ARGS from $conf"
    mark_stage serving fail
    return
  fi
  local m port url owner
  m=$(model_path "$k")
  port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); p=s.getsockname()[1]; s.close(); print(p)' 2>/dev/null || true)
  [ -n "$port" ] || port=$(( 8192 + RANDOM % 100 ))
  url="http://127.0.0.1:$port"
  "$server" -m "$m" -ngl 99 -t 4 -c "$ctx" -np "$np" -lv 4 --host 127.0.0.1 --port "$port" --metrics \
    "${extra[@]}" > "$d/server.txt" 2>&1 &
  local spid=$!
  CLEANUP_PIDS+=("$spid")
  local ready=0 deadline
  deadline=$(( $(date +%s) + T_SERVER_START ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    kill -0 "$spid" 2>/dev/null || break
    if curl -fsS --max-time 2 "$url/health" >/dev/null 2>&1; then
      owner=$(port_owner_pid "$port" || true)
      if [ "$owner" = "$spid" ]; then ready=1; break; fi
    fi
    sleep 1
  done
  if [ "$ready" != 1 ] || ! device_evidence "$d/server.txt" 1; then
    row serving startup FAIL "" "" FAIL \
      "batch-4b server not ready on port $port with the Radeon and full offload in ${T_SERVER_START}s; see $d/server.txt"
    stop_pid "$spid"
    forget_pid "$spid"
    mark_stage serving fail
    return
  fi
  local wrc=0
  timeout -k 10 900 python3 "$SCRIPT_DIR/workload.py" --check-serving --port "$port" --out "$d/workload" \
    > "$d/workload.txt" 2>&1 || wrc=$?
  # The server that answered must still be the one started here: alive and
  # still the owner of the port when the verdict is taken.
  local alive_ok=1
  if ! kill -0 "$spid" 2>/dev/null || [ "$(port_owner_pid "$port" || true)" != "$spid" ]; then
    alive_ok=0
  fi
  stop_pid "$spid"
  forget_pid "$spid"
  local summary
  summary=$(grep -m1 '^workload:' "$d/workload.txt" || true)
  # Every serving row of the check becomes a gate row with its own verdict.
  local -A seen=()
  local slots_seen=""
  if [ -f "$d/workload/results.tsv" ]; then
    while IFS=$'\t' read -r cat metric value status detail; do
      [ "$cat" = serving ] || continue
      case "$status" in
        PASS|FAIL|NOTE) ;;
        *) status=FAIL; detail="unrecognized status in workload results: ${detail:-}" ;;
      esac
      row serving "$metric" "$value" "" "" "$status" "${detail:0:160}"
      seen[$metric]=$status
      [ "$metric" = slots ] && slots_seen=$value
    done < "$d/workload/results.tsv"
  fi
  # Exit 0 alone is not evidence: each serving patch needs its own PASS row,
  # and the server must expose the profile's slot count.
  local need missing_rows=""
  for need in long_prefill_peak short_during_long_prefill admission_503; do
    [ "${seen[$need]:-}" = PASS ] || missing_rows="$missing_rows $need"
  done
  if [ -n "$missing_rows" ]; then
    row serving required-rows "missing:${missing_rows}" "" "" FAIL "the check must PASS each of 0014, 0015, 0011"
    wrc=$(( wrc == 0 ? 1 : wrc ))
  fi
  if [ "$slots_seen" != "$np" ]; then
    row serving slots-match "${slots_seen:-none}" "$np" "" FAIL "server slots differ from the batch-4b profile (NP=$np)"
    wrc=$(( wrc == 0 ? 1 : wrc ))
  fi
  if [ "$alive_ok" != 1 ]; then
    row serving server-owner "lost" "$spid" "" FAIL "the started server died or lost port $port during the check"
    wrc=$(( wrc == 0 ? 1 : wrc ))
  fi
  if [ "$wrc" -eq 0 ]; then
    row serving check-serving "exit 0" "" "" PASS "${summary:-workload --check-serving}"
    mark_stage serving ok
  else
    row serving check-serving "exit $wrc" "" "" FAIL "${summary:-no summary}; see $d/workload.txt"
    mark_stage serving fail
  fi
}

# --- baseline update --------------------------------------------------------
update_baseline() {
  local new="$OUT/gate-baseline.new.tsv" drc run tree models gpu
  run=$(basename "$OUT")
  tree=$(awk '{ sub(/\r$/, "") } $1 == "tree" { print $2; exit }' "$PATCH_DIR/MANIFEST" 2>/dev/null)
  models=$(printf '%s ' "${MODEL_KEYS[@]}"); models=${models% }
  gpu=${DEV:-none}
  if ! awk -F'\t' -v OFS='\t' -v blocked="$PROMOTE_BAD" -v run="$run" \
      -v hdr_tree="${tree:-none}" -v hdr_models="$models" -v hdr_gpu="$gpu" '
    BEGIN {
      # The header ties the tolerances to the series, model set and GPU they
      # were measured on; a later gate run refuses a mismatch.
      print "# series-tree " hdr_tree
      print "# model-set " hdr_models
      print "# gpu " hdr_gpu
    }
    function unit(m) {
      if (m ~ /^ppl:/) return "ppl"
      if (m ~ /^kld:/) return "kld"
      if (m ~ /^topp:/) return "pct"
      if (m ~ /^nmse:/) return "nmse"
      if (m ~ /^(bench|batched|aggregate):/) return "t/s"
      return ""
    }
    function declared(m) { return m ~ /^(ppl|kld|topp|nmse|bench|batched|aggregate):/ }
    function numeric(v) { return v ~ /^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$/ }
    # Validate a candidate by its metric domain: KLD may be 0, top-p is a percent.
    function domain_ok(m, v) {
      if (m ~ /^kld:/) return v + 0 >= 0
      if (m ~ /^topp:/) return v + 0 >= 0 && v + 0 <= 100
      return v + 0 > 0
    }
    NR == FNR {
      if ($1 == "check") next
      # Only validated numeric measurements of declared metrics whose producer
      # verdict passed (device, arm, split, exit) and whose row is PASS. NOTE
      # (e.g. a candidate run, an unseeded baseline or a known failure) and SKIP
      # rows are never promoted; FAIL rows are a separate, explicit decision.
      if (declared($2) && numeric($3) && domain_ok($2, $3) &&
          index(blocked, " " $2 " ") == 0 && $6 == "PASS") {
        k = $1 SUBSEP $2; v[k] = $3; t[k] = $5
      } else if ($6 == "FAIL") {
        print "not promoted (FAIL): " $1 "/" $2 " = " $3 > "/dev/stderr"
      }
      next
    }
    /^#/ {
      # The old header is replaced by the fresh one printed in BEGIN.
      if ($0 ~ /^#[[:space:]]*(series-tree|model-set|gpu)([[:space:]]|$)/) next
      print; next
    }
    {
      k = $1 SUBSEP $2
      if (k in v) { $3 = v[k]; $6 = "updated from " run }
      else print "retained (not measured in this run; review before promoting): " $1 "/" $2 " = " $3 > "/dev/stderr"
      seen[k] = 1
      print
    }
    END {
      for (k in v) if (!(k in seen)) { split(k, a, SUBSEP); print a[1], a[2], v[k], t[k], unit(a[2]), "new from " run }
    }
  ' "$OUT/results.tsv" "$BASELINE" > "$new"; then
    echo "gate: cannot write $new" >&2
    exit 2
  fi
  # The finished candidate must pass the same validation as the tracked file.
  validate_baseline_file "$new"
  echo "== baseline diff (- tracked, + measured)"
  diff -u "$BASELINE" "$new"
  drc=$?
  if [ "$drc" -gt 1 ]; then
    echo "gate: diff failed (exit $drc)" >&2
    exit 2
  fi
  echo "written: $new (the tracked file is not changed)"
}

# --- summary and lifecycle --------------------------------------------------
write_summary() {
  local s
  {
    printf 'gate %s: %s mode\n' "$(date -Is)" "$MODE"
    printf 'output: %s\n' "$OUT"
    for s in PASS FAIL NOTE SKIP WARN; do
      printf '  %-4s %d\n' "$s" "${COUNTS[$s]:-0}"
    done
    if [ "${#FAILS[@]}" -gt 0 ]; then
      printf '\nfailures:\n'
      printf '  - %s\n' "${FAILS[@]}"
    fi
  } > "$OUT/summary.txt" || { echo "gate: cannot write $OUT/summary.txt" >&2; exit 2; }
  cat "$OUT/summary.txt"
}

cannot_run() {
  row gate setup "" "" "" FAIL "$*"
  write_summary
  exit 2
}

forget_pid() { # PID
  local p=$1 q
  local -a out=()
  for q in ${CLEANUP_PIDS[@]+"${CLEANUP_PIDS[@]}"}; do
    [ "$q" = "$p" ] || out+=("$q")
  done
  CLEANUP_PIDS=(${out[@]+"${out[@]}"})
}

stop_pid() { # PID: TERM, bound the wait, then KILL
  local p=$1 i
  kill -0 "$p" 2>/dev/null || return 0
  kill "$p" 2>/dev/null || true
  for i in $(seq 1 20); do
    kill -0 "$p" 2>/dev/null || break
    sleep 0.5
  done
  if kill -0 "$p" 2>/dev/null; then
    kill -9 "$p" 2>/dev/null || true
  fi
  wait "$p" 2>/dev/null || true
}

cleanup() {
  stop_heat
  local p
  for p in ${CLEANUP_PIDS[@]+"${CLEANUP_PIDS[@]}"}; do
    stop_pid "$p"
  done
  CLEANUP_PIDS=()
}

parse_args() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --quick) MODE=quick ;;
      --full) MODE=full ;;
      --update-baseline) UPDATE=1 ;;
      --allow-battery) ALLOW_BATTERY=1 ;;
      --allow-aspm-powersave) ALLOW_ASPM=1 ;;
      --candidate) CANDIDATE=1 ;;
      --out)
        [ $# -ge 2 ] || die2 "--out needs a directory"
        OUT=$2
        shift
        ;;
      --out=*) OUT=${1#--out=} ;;
      -h|--help) usage; exit 0 ;;
      *) die2 "unknown option: $1 (see --help)" ;;
    esac
    shift
  done
}

# Clear inherited split and Vulkan tuning overrides; each arm sets what it needs.
clear_overrides() {
  local v
  unset LLAMA_WEIGHT_SPLIT LLAMA_WEIGHT_SPLIT_MODE 2>/dev/null || true
  for v in $(env | sed -n 's/^\(GGML_VK_[A-Z0-9_]*\)=.*/\1/p'); do
    [ "$v" = GGML_VK_VISIBLE_DEVICES ] || unset "$v"
  done
}

main() {
  parse_args "$@"
  clear_overrides
  if [ "$CANDIDATE" = 1 ] && [ "$UPDATE" = 1 ]; then
    die2 "--update-baseline cannot be combined with --candidate (a candidate run is not certifying)"
  fi
  [ -n "$OUT" ] || OUT=$PWD/gate-results/$(date +%Y%m%d-%H%M%S)
  # Exclusive mkdir: two starts can never claim the same output directory.
  mkdir -p "$(dirname "$OUT")" || die2 "cannot create $(dirname "$OUT")"
  mkdir "$OUT" 2>/dev/null || die2 "output directory already exists or cannot be created (use a fresh one): $OUT"
  if ! printf 'check\tmetric\tmeasured\tbaseline\ttolerance\tstatus\tdetail\n' > "$OUT/results.tsv"; then
    die2 "cannot write $OUT/results.tsv"
  fi
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  command -v curl >/dev/null 2>&1 || cannot_run "curl not found"
  command -v python3 >/dev/null 2>&1 || cannot_run "python3 not found"
  command -v timeout >/dev/null 2>&1 || cannot_run "timeout not found"
  [ -f "$BASELINE" ] || cannot_run "baseline not found: $BASELINE"
  validate_baseline

  echo "gate: $MODE mode, output $OUT"
  if [ "$CANDIDATE" = 1 ]; then
    row gate candidate yes "" "" NOTE "non-certifying run: build-identification problems are NOTEs and the baseline is not updated"
  fi
  check_environment
  check_kernel
  check_models
  check_perf
  check_server
  check_serving

  # Required coverage: every stage must have completed, not been skipped.
  local s missing=0
  for s in environment kernel model-correctness performance server-smoke serving; do
    case "${STAGE[$s]:-none}" in
      ok) ;;
      *) row gate "stage:$s" "${STAGE[$s]:-none}" "" "" FAIL "required stage did not complete"; missing=1 ;;
    esac
  done

  # A failed identity (or any environment FAIL) blocks baseline promotion:
  # do not even create gate-baseline.new.tsv from an unverified build.
  if [ "$UPDATE" = 1 ]; then
    # Every stage must also have completed: a new header over rows this run never
    # measured would relabel old tolerances as belonging to this tree.
    # A correctness or server FAIL also blocks it: a stage can finish "ok"
    # with FAIL rows in it. Performance FAILs do not: re-measuring speed is what
    # an update is for, and each such row is printed as "not promoted".
    local cfail
    cfail=$(awk -F'\t' '$6 == "FAIL" && $1 ~ /^(environment|kernel-correctness|model-correctness|server-smoke|serving|gate)$/ { n++ } END { print n + 0 }' "$OUT/results.tsv")
    if [ "${STAGE[environment]:-none}" = ok ] && [ "$missing" -eq 0 ] && [ "$cfail" -eq 0 ]; then
      update_baseline
    else
      row gate update-baseline "" "" "" FAIL "not written: identity, a stage, or $cfail correctness/server row(s) failed"
    fi
  fi
  write_summary
  [ "${COUNTS[FAIL]:-0}" -gt 0 ] && exit 1
  [ "$missing" -gt 0 ] && exit 1
  exit 0
}

main "$@"
