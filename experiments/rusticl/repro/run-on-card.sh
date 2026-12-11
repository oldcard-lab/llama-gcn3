#!/bin/bash
# Usage: run-on-card.sh [wait-pid]
[ -n "${1:-}" ] && while kill -0 "$1" 2>/dev/null; do sleep 10; done
OUT=$HOME/results/rclrepro-$(date +%Y%m%d); mkdir -p "$OUT"; cd "$HOME/rusticl-repro"
exec > >(tee -a "$OUT/run-log.txt") 2>&1
echo "== mm repro rusticl $(date -Is)"
RUSTICL_ENABLE=radeonsi timeout 1800 ./rusticl_mm_repro -r 3 2>&1 | grep -v 'warning\|\^\|pragma' > "$OUT/mm-rusticl.txt"; echo "exit $?"
grep -E '^(PASS|FAIL|ALL|SOME)|rep [0-9]' "$OUT/mm-rusticl.txt"
if [ -x ./rusticl_repro ]; then echo "== repro a"; RUSTICL_ENABLE=radeonsi timeout 1800 ./rusticl_repro > "$OUT/repro-a.txt" 2>&1; echo "exit $?"; grep -iE 'FAIL|SKIP|PASS' "$OUT/repro-a.txt" | head -60; fi
echo "== done $(date -Is)"
