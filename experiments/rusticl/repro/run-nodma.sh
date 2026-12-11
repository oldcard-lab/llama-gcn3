#!/bin/bash
# Same reproducers with radeonsi debug switches that change the transfer path.
[ -n "${1:-}" ] && while kill -0 "$1" 2>/dev/null; do sleep 10; done
OUT=$HOME/results/rclrepro2-$(date +%Y%m%d); mkdir -p "$OUT"; cd "$HOME/rusticl-repro"
exec > >(tee -a "$OUT/run-log.txt") 2>&1
for dbg in nodma nodma,nowc; do
  echo "== AMD_DEBUG=$dbg $(date -Is)"
  AMD_DEBUG=$dbg RUSTICL_ENABLE=radeonsi timeout 900 ./rusticl_repro > "$OUT/repro-a-$dbg.txt" 2>&1; echo "exit=$?"
  grep -E 'copy|RESULT' "$OUT/repro-a-$dbg.txt"
  AMD_DEBUG=$dbg RUSTICL_ENABLE=radeonsi timeout 900 ./rusticl_mm_repro -m 131072 -K 256 -r 1 2>&1 | grep -E '^(PASS|FAIL)'
done
echo "== done $(date -Is)"
