#!/usr/bin/env bash
# Download one model listed in models.tsv and verify its sha256.
# Usage: fetch-model.sh KEY [DIR] [--allow-unverified]   (default DIR: $HOME/models)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODELS_TSV=$SCRIPT_DIR/models.tsv
ALLOW_UNVERIFIED=0
KEY=
DIR=$HOME/models

die() { echo "error: $*" >&2; exit 1; }

for arg in "$@"; do
  case "$arg" in
    --allow-unverified) ALLOW_UNVERIFIED=1 ;;
    -*) die "unknown option: $arg" ;;
    *) if [ -z "$KEY" ]; then KEY=$arg; else DIR=$arg; fi ;;
  esac
done
[ -n "$KEY" ] || die "usage: $0 KEY [DIR] [--allow-unverified]"
[ -f "$MODELS_TSV" ] || die "models.tsv not found: $MODELS_TSV"
command -v curl >/dev/null 2>&1 || die "curl not found"

ROW=$(awk -F'\t' -v key="$KEY" '$1 == key { print; exit }' "$MODELS_TSV")
[ -n "$ROW" ] || die "unknown model key: $KEY (see $MODELS_TSV)"
REPO=$(printf '%s\n' "$ROW" | cut -f2)
FILE=$(printf '%s\n' "$ROW" | cut -f3)
SHA=$(printf '%s\n' "$ROW" | cut -f4)

if [ "$REPO" = TODO ] || [ -z "$REPO" ]; then die "$KEY has no hf_repo yet (TODO in models.tsv)"; fi
if [ "$FILE" = TODO ] || [ -z "$FILE" ]; then die "$KEY has no file name yet (TODO in models.tsv)"; fi

VERIFY=1
if [ "$SHA" = TODO ] || [ -z "$SHA" ]; then
  if [ "$ALLOW_UNVERIFIED" != 1 ]; then
    die "$KEY has no sha256 yet; pass --allow-unverified to download it anyway"
  fi
  VERIFY=0
else
  case "$SHA" in *[!0-9a-f]*) die "$KEY has an invalid sha256: $SHA" ;; esac
  [ "${#SHA}" -eq 64 ] || die "$KEY has an invalid sha256 length: $SHA"
  command -v sha256sum >/dev/null 2>&1 || die "sha256sum not found"
fi

mkdir -p "$DIR"
FINAL=$DIR/$FILE
PART=$FINAL.part
URL=https://huggingface.co/$REPO/resolve/main/$FILE

if [ -f "$FINAL" ]; then
  if [ "$VERIFY" = 0 ]; then
    echo "have $FILE (unverified)"
    exit 0
  fi
  if [ "$(sha256sum "$FINAL" | awk '{print $1}')" = "$SHA" ]; then
    echo "have $FILE (sha256 ok)"
    exit 0
  fi
  echo "$FINAL has the wrong sha256; downloading it again" >&2
fi

echo "downloading $URL"
curl -fL --retry 5 --retry-delay 2 -C - -o "$PART" "$URL"

if [ "$VERIFY" = 1 ]; then
  GOT=$(sha256sum "$PART" | awk '{print $1}')
  if [ "$GOT" != "$SHA" ]; then
    echo "sha256 mismatch for $FILE" >&2
    echo "  expected $SHA" >&2
    echo "  got      $GOT" >&2
    echo "kept $PART" >&2
    exit 1
  fi
else
  echo "warning: $FILE was not verified (--allow-unverified)" >&2
fi

mv "$PART" "$FINAL"
echo "ok $FINAL"
