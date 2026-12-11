#!/usr/bin/env bash
# Record the sha256 of every patch in MANIFEST, keeping its base and tree pins.
# Run after changing or adding a patch:  bash make-manifest.sh
set -euo pipefail
cd "$(dirname "$0")"

MANIFEST=MANIFEST
[ -f "$MANIFEST" ] || { echo "error: $MANIFEST not found" >&2; exit 1; }
command -v sha256sum >/dev/null 2>&1 || { echo "error: sha256sum not found" >&2; exit 1; }

tree=$(awk '$1 == "tree" { print $2; exit }' "$MANIFEST")
base=$(awk '$1 == "base" { print $2; exit }' "$MANIFEST")
[ -n "$tree" ] && [ -n "$base" ] || { echo "error: $MANIFEST needs base and tree lines" >&2; exit 1; }

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
{
  echo "# patch manifest"
  echo "base $base"
  echo "tree $tree"
  for p in [0-9][0-9][0-9][0-9]-*.patch; do
    [ -e "$p" ] || continue
    printf 'sha256 %s %s\n' "$(sha256sum "$p" | awk '{print $1}')" "$p"
  done
} > "$tmp"
mv "$tmp" "$MANIFEST"
trap - EXIT
echo "updated $MANIFEST"
