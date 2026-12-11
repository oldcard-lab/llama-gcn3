#!/usr/bin/env bash
# Fetch Khronos OpenCL-Headers and OpenCL-ICD-Loader at a pinned tag (shallow).
# usage: tools/fetch-opencl-sdk.sh <dest dir> [tag]
set -euo pipefail
dest=${1:?dest dir}; tag=${2:-v2026.05.29}
mkdir -p "$dest"
for repo in OpenCL-Headers OpenCL-ICD-Loader; do
  if [ ! -d "$dest/$repo/.git" ]; then
    git clone -q --depth 1 --branch "$tag" "https://github.com/KhronosGroup/$repo.git" "$dest/$repo"
  fi
  echo "$repo $(git -C "$dest/$repo" rev-parse HEAD) $tag"
done
