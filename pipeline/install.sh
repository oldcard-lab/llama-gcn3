#!/usr/bin/env bash
# Build llama.cpp with the Vulkan backend and the GCN patch series.
# Usage: install.sh [PREFIX]        (default: $HOME/llama-gcn)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PREFIX=${1:-$HOME/llama-gcn}
SRC=$PREFIX/src
BUILD=$PREFIX/build
PATCH_DIR=${PATCH_DIR:-$SCRIPT_DIR/../patches-vulkan}
PIN=b1b770d90d94cad9e9ea5b993bdbc383a522fb28
UPSTREAM=https://github.com/ggml-org/llama.cpp
TARGETS=(llama-server llama-cli llama-bench llama-batched-bench llama-perplexity llama-results test-backend-ops)

die() { echo "error: $*" >&2; exit 1; }

# --- dependencies -----------------------------------------------------------
# Never runs apt: it only reports what is missing.
MISSING=()
if command -v dpkg >/dev/null 2>&1; then
  for pkg in build-essential cmake git glslc libvulkan-dev spirv-headers \
             mesa-vulkan-drivers vulkan-tools; do
    dpkg -s "$pkg" >/dev/null 2>&1 || MISSING+=("$pkg")
  done
else
  for cmd in cmake git glslc vulkaninfo; do
    command -v "$cmd" >/dev/null 2>&1 || MISSING+=("$cmd")
  done
fi
if [ "${#MISSING[@]}" -gt 0 ]; then
  echo "missing build dependencies: ${MISSING[*]}" >&2
  echo "install them with:" >&2
  echo "  sudo apt install -y ${MISSING[*]}" >&2
  exit 1
fi
command -v nproc >/dev/null 2>&1 || die "nproc not found"
command -v sha256sum >/dev/null 2>&1 || die "sha256sum not found"

[ -d "$PATCH_DIR" ] || die "patch directory not found: $PATCH_DIR"
MANIFEST=$PATCH_DIR/MANIFEST
[ -f "$MANIFEST" ] || die "patch manifest not found: $MANIFEST"
mkdir -p "$PREFIX"

# --- patch manifest ---------------------------------------------------------
# MANIFEST pins the series: `base <pin prefix>`, `tree <tree after the series>`
# and one `sha256 HASH FILE` line per patch. The set of patches must match it
# exactly, and the tree is checked again after applying.
MANIFEST_TREE=$(awk '{ sub(/\r$/, "") } $1 == "tree" { print $2; exit }' "$MANIFEST")
MANIFEST_BASE=$(awk '{ sub(/\r$/, "") } $1 == "base" { print $2; exit }' "$MANIFEST")
[ -n "$MANIFEST_TREE" ] || die "$MANIFEST has no tree line"
[ -n "$MANIFEST_BASE" ] || die "$MANIFEST has no base line"
case "$PIN" in
  "$MANIFEST_BASE"*) ;;
  *) die "MANIFEST base $MANIFEST_BASE is not the pin $PIN" ;;
esac

MANIFEST_PATCHES=()
MANIFEST_HASHES=()
while read -r kind hash name; do
  [ "$kind" = sha256 ] || continue
  [ -n "$name" ] || die "malformed patch line in $MANIFEST: $kind $hash"
  MANIFEST_PATCHES+=("$name")
  MANIFEST_HASHES+=("$hash")
done < <(tr -d '\r' < "$MANIFEST")
[ "${#MANIFEST_PATCHES[@]}" -gt 0 ] || die "$MANIFEST lists no patches"

# Exactly the listed patches: an extra file is as suspicious as a missing one.
for p in "$PATCH_DIR"/*.patch; do
  [ -e "$p" ] || continue
  b=$(basename "$p")
  found=0
  for name in "${MANIFEST_PATCHES[@]}"; do
    [ "$name" = "$b" ] && { found=1; break; }
  done
  [ "$found" = 1 ] || die "unexpected patch (not in MANIFEST): $b"
done
i=0
while [ "$i" -lt "${#MANIFEST_PATCHES[@]}" ]; do
  p=$PATCH_DIR/${MANIFEST_PATCHES[$i]}
  [ -f "$p" ] || die "patch listed in MANIFEST is missing: ${MANIFEST_PATCHES[$i]}"
  h=${MANIFEST_HASHES[$i]}
  [ "$h" != "-" ] || die "no sha256 recorded in MANIFEST for ${MANIFEST_PATCHES[$i]} (run make-manifest.sh)"
  got=$(sha256sum "$p" | awk '{print $1}')
  [ "$got" = "$h" ] || die "sha256 mismatch for ${MANIFEST_PATCHES[$i]}: $got (MANIFEST says $h)"
  i=$((i + 1))
done

# --- source and patches -----------------------------------------------------
# True when the pin is an ancestor and the tree is exactly the one MANIFEST
# describes, with no tracked or untracked change in the working directory.
patches_applied() {
  [ -d "$SRC/.git" ] || return 1
  git -C "$SRC" merge-base --is-ancestor "$PIN" HEAD 2>/dev/null ||
    [ "$(cat "$SRC/.git/llama-gcn-pin" 2>/dev/null)" = "$PIN" ] || return 1
  [ "$(git -C "$SRC" rev-parse 'HEAD^{tree}' 2>/dev/null)" = "$MANIFEST_TREE" ] || return 1
  [ -z "$(git -C "$SRC" status --porcelain 2>/dev/null)" ] || return 1
  return 0
}

WORK_SRC=$SRC
TARBALL_TMP=
if patches_applied; then
  echo "source already at $PIN with the patch series applied; skipping to the build"
else
  if [ ! -d "$SRC/.git" ]; then
    if [ -e "$SRC" ]; then die "$SRC exists but is not a git checkout"; fi
    # Fetch only the pinned commit: a full clone is several hundred MB and can time out on slow links.
    echo "fetching llama.cpp $PIN into $SRC"
    git init --quiet "$SRC"
    git -C "$SRC" remote add origin "$UPSTREAM"
  fi
  PIN_TREE_ONLY=0
  if ! git -C "$SRC" cat-file -e "$PIN^{commit}" 2>/dev/null; then
    if ! git -C "$SRC" fetch --quiet --depth 1 origin "$PIN"; then
      # Fallback: the source tarball of the pinned commit, unpacked into an
      # EMPTY fresh directory (never over the existing checkout), committed
      # locally so the patches can be applied. The checkout is replaced only
      # after the whole series applies and the tree matches MANIFEST.
      echo "shallow fetch failed; downloading the source tarball instead"
      TARBALL_TMP=$(mktemp -d)
      trap 'rm -rf "$TARBALL_TMP"' EXIT
      curl -fsSL --retry 5 -o "$TARBALL_TMP/src.tar.gz" "$UPSTREAM/archive/$PIN.tar.gz" || die "download failed"
      mkdir -p "$TARBALL_TMP/src"
      tar -xzf "$TARBALL_TMP/src.tar.gz" -C "$TARBALL_TMP/src" --strip-components=1 || die "extract failed"
      git init --quiet "$TARBALL_TMP/src"
      git -C "$TARBALL_TMP/src" add -A
      git -C "$TARBALL_TMP/src" -c user.name="llama-gcn build" -c user.email="llama-gcn@localhost" \
        commit --quiet -m "llama.cpp $PIN (source tarball)"
      WORK_SRC=$TARBALL_TMP/src
      PIN_TREE_ONLY=1
    fi
  fi
  if [ "${PIN_TREE_ONLY:-0}" = 1 ]; then
    echo "$PIN" > "$WORK_SRC/.git/llama-gcn-pin"   # tarball source: HEAD is a local commit of that tree
  else
    echo "checking out $PIN"
    git -C "$WORK_SRC" -c advice.detachedHead=false checkout --quiet "$PIN"
    HEAD_REV=$(git -C "$WORK_SRC" rev-parse HEAD)
    [ "$HEAD_REV" = "$PIN" ] || die "HEAD is $HEAD_REV, expected $PIN"
  fi

  # Apply in MANIFEST order, not glob order: the series is ordered and the
  # final tree check depends on it.
  for name in "${MANIFEST_PATCHES[@]}"; do
    p=$PATCH_DIR/$name
    echo "applying $name"
    if ! git -C "$WORK_SRC" -c user.name="llama-gcn build" \
         -c user.email="llama-gcn@localhost" am "$p"; then
      echo "git am failed on $name" >&2
      echo "resolve it in $WORK_SRC (git am --abort resets the series), then rerun" >&2
      exit 1
    fi
  done
fi

# The series must produce exactly the pinned tree: this catches a changed,
# reordered or partially applied patch even when `git am` still succeeds.
TREE=$(git -C "$WORK_SRC" rev-parse 'HEAD^{tree}')
[ "$TREE" = "$MANIFEST_TREE" ] ||
  die "patched tree is $TREE, expected $MANIFEST_TREE from MANIFEST (a patch differs or is out of order)"

# The tree check above reads HEAD, not the working directory: an unstaged edit
# outside the patch hunks would still be compiled into a binary that BUILD-ID
# labels with the pinned tree, and the gate's tree-and-digest check would pass.
# Refuse any tracked or untracked change so the build matches the verified tree.
SRC_STATUS=$(git -C "$WORK_SRC" status --porcelain) || die "cannot read the state of $WORK_SRC (git status failed)"
if [ -n "$SRC_STATUS" ]; then
  echo "source tree is not clean:" >&2
  git -C "$WORK_SRC" status --short >&2
  die "$WORK_SRC has uncommitted changes; commit or discard them so the build matches $MANIFEST_TREE"
fi

# A tarball-built tree replaces the checkout only now: the patches applied and
# the tree is exactly the manifest's. The old checkout is moved aside to
# ~/trash, never deleted: it may hold local edits or untracked files.
if [ "$WORK_SRC" != "$SRC" ]; then
  if [ -e "$SRC" ]; then
    OLD_SRC_DEST="$HOME/trash/llama.cpp-src-$(date +%Y%m%d-%H%M%S)-$$"
    mkdir -p "$HOME/trash" || die "cannot create $HOME/trash"
    mv "$SRC" "$OLD_SRC_DEST" || die "cannot move the old checkout $SRC aside"
    echo "old checkout moved to $OLD_SRC_DEST"
  fi
  mv "$WORK_SRC" "$SRC"
  rm -rf "$TARBALL_TMP"
  trap - EXIT
fi

# --- build ------------------------------------------------------------------
echo "configuring in $BUILD"
CMAKE_OPTS=(
  -DGGML_VULKAN=ON
  -DCMAKE_BUILD_TYPE=Release
  -DLLAMA_CURL=OFF
  -DLLAMA_OPENSSL=OFF
  -DLLAMA_USE_PREBUILT_UI=OFF
  -DLLAMA_BUILD_UI=OFF
  -DLLAMA_BUILD_HTML=OFF
)
# Configure fresh: a cache left by an earlier experiment (e.g. GGML_OPENCL=ON)
# would otherwise decide what gets built while BUILD-ID claims the expected tree.
# Read the help into a variable first: `cmake --help | grep -q` dies with SIGPIPE
# (141) under pipefail and silently took the fallback.
CMAKE_HELP=$(cmake --help 2>/dev/null || true)
case "$CMAKE_HELP" in
  *--fresh*)
    cmake --fresh -S "$SRC" -B "$BUILD" "${CMAKE_OPTS[@]}" ;;
  *)
    # Older CMake: drop the whole configure state, not just the cache file.
    if [ -d "$BUILD" ]; then
      mkdir -p "$HOME/trash"
      for f in CMakeCache.txt CMakeFiles; do
        if [ -e "$BUILD/$f" ]; then mv "$BUILD/$f" "$HOME/trash/build-$f-$(date +%Y%m%d-%H%M%S)-$$"; fi
      done
    fi
    cmake -S "$SRC" -B "$BUILD" "${CMAKE_OPTS[@]}" ;;
esac

echo "building: ${TARGETS[*]}"
BUILD_ID=$BUILD/bin/BUILD-ID
# A failed build must not leave an older identity beside newer binaries.
rm -f "$BUILD_ID"
cmake --build "$BUILD" -j"$(nproc)" --target "${TARGETS[@]}"

[ -x "$BUILD/bin/llama-server" ] || die "build did not produce $BUILD/bin/llama-server"
# Write through a temp file so an aborted hash never leaves a partial identity.
BUILD_ID_TMP=$BUILD_ID.tmp.$$
trap 'rm -f "$BUILD_ID_TMP"' EXIT
# Hash one file or abort: an unreadable file must never become an empty digest
# that the gate would then skip.
hash_file() { # PATH
  local h
  h=$(sha256sum "$1") || die "cannot hash $1"
  h=${h%% *}
  [ -n "$h" ] || die "empty sha256 for $1"
  printf '%s\n' "$h"
}
{
  echo "tree $TREE"
  echo "date $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "config ${CMAKE_OPTS[*]}"
  # Every executable the gate runs, and every *.so* entry in the build's bin
  # and lib dirs: a regular file records its digest, a symlink records its
  # exact target. Paths are relative to the build root; gate.sh verifies each
  # line, requires every build file to be listed, and fails on a mismatch.
  # Every executable in bin, not just this build's targets: the gate requires
  # each one to be listed, so a stale binary from an older build shows up.
  for f in "$BUILD"/bin/*; do
    t=$(basename "$f")
    case "$t" in *.so*|BUILD-ID|BUILD-ID.tmp.*) continue ;; esac
    [ -L "$f" ] || { [ -f "$f" ] && [ -x "$f" ]; } || continue
    if [ -L "$BUILD/bin/$t" ]; then
      printf 'link bin/%s -> %s\n' "$t" "$(readlink "$BUILD/bin/$t")"
    elif [ -f "$BUILD/bin/$t" ]; then
      h=$(hash_file "$BUILD/bin/$t")
      printf 'bin/%s %s\n' "$t" "$h"
    else
      die "$BUILD/bin/$t is neither a regular file nor a symlink"
    fi
  done
  for dir in "$BUILD/bin" "$BUILD/lib"; do
    [ -d "$dir" ] || continue
    rel=${dir#$BUILD/}
    for f in "$dir"/*.so*; do
      [ -e "$f" ] || [ -L "$f" ] || continue
      p="$rel/$(basename "$f")"
      if [ -L "$f" ]; then
        printf 'link %s -> %s\n' "$p" "$(readlink "$f")"
      elif [ -f "$f" ]; then
        h=$(hash_file "$f")
        printf '%s %s\n' "$p" "$h"
      fi
    done
  done
} > "$BUILD_ID_TMP"
mv -f "$BUILD_ID_TMP" "$BUILD_ID"
trap - EXIT

echo
echo "binaries are in $BUILD/bin:"
for t in "${TARGETS[@]}"; do
  [ -x "$BUILD/bin/$t" ] && echo "  $BUILD/bin/$t"
done
echo
echo "next: bash $SCRIPT_DIR/preflight.sh"

# --- user service -----------------------------------------------------------
# The unit runs serve.sh through bash (the script is not executable in git) from
# this checkout's absolute pipeline directory.
UNIT_DIR=$HOME/.config/systemd/user
ENV_FILE=$HOME/.config/llama-gcn.env
mkdir -p "$UNIT_DIR"
UNIT_SRC=$(cat "$SCRIPT_DIR/llama-gcn.service")
printf '%s\n' "${UNIT_SRC//@PIPELINE_DIR@/$SCRIPT_DIR}" > "$UNIT_DIR/llama-gcn.service"
if [ ! -e "$ENV_FILE" ]; then
  (
    umask 077
    {
      printf 'PROFILE=chat-4b\n'
      # serve.sh and gate.sh default to $HOME/llama-gcn/build/bin; point them at
      # this install when PREFIX was not the default (quoted: the path may have spaces).
      if [ "$BUILD/bin" != "$HOME/llama-gcn/build/bin" ]; then
        printf 'LLAMA_BIN_DIR="%s"\n' "$BUILD/bin"
      fi
    } > "$ENV_FILE"
  )
fi
# Rewrite LLAMA_BIN_DIR on every install, including a reinstall back to the
# default prefix (which removes a stale custom line). The edit goes through a
# temp file in the same directory and is renamed over the live file: a failed
# read or a full disk can never truncate it, and other settings are kept.
tmp_env=$(mktemp "$ENV_FILE.XXXXXX")
grc=0
grep -v '^LLAMA_BIN_DIR=' "$ENV_FILE" > "$tmp_env" || grc=$?
# grep 1 = every line was LLAMA_BIN_DIR (nothing left to keep), which is fine.
if [ "$grc" -gt 1 ]; then rm -f "$tmp_env"; die "cannot read $ENV_FILE (grep exit $grc)"; fi
if [ "$BUILD/bin" != "$HOME/llama-gcn/build/bin" ]; then
  printf 'LLAMA_BIN_DIR="%s"\n' "$BUILD/bin" >> "$tmp_env"
fi
chmod 600 "$tmp_env"
mv -f "$tmp_env" "$ENV_FILE"
[ "$(stat -c %a "$ENV_FILE" 2>/dev/null || echo 600)" = 600 ] || chmod 600 "$ENV_FILE"
echo
echo "installed the user service:"
echo "  $UNIT_DIR/llama-gcn.service"
echo "  $ENV_FILE (mode 600; set PROFILE, PORT, LLAMA_API_KEY_FILE, GGML_VK_* there)"
echo "enable it with (not run by this script):"
echo "  systemctl --user daemon-reload"
echo "  systemctl --user enable --now llama-gcn.service"
echo "  journalctl --user -u llama-gcn.service -f"

echo
echo "recommended (needs sudo, not run by this script): the CPU wake-up latency service, which makes"
echo "GPU waits faster and cooler than spinning; serve.sh uses it automatically when it is active:"
echo "  sudo install -m 0755 $SCRIPT_DIR/pmqos/pmqos-hold.py /usr/local/libexec/llama-gcn-pmqos-hold"
echo "  sudo install -m 0644 $SCRIPT_DIR/pmqos/llama-gcn-pmqos.service /etc/systemd/system/"
echo "  sudo systemctl enable --now llama-gcn-pmqos.service"
echo "optional (needs sudo, not run by this script): CPU turbo off while a GPU-only profile serves (TURBO=off in"
echo "batch-4b, chat-4b, small-1b; the CPU and GPU share one cooler). serve.sh uses it when the helper is installed"
echo "and sudo -n may run it:"
echo "  sudo install -m 0755 $SCRIPT_DIR/turbo/llama-gcn-turbo /usr/local/libexec/llama-gcn-turbo"
echo "  echo '$(id -un) ALL=(root) NOPASSWD: /usr/local/libexec/llama-gcn-turbo' | sudo tee /etc/sudoers.d/llama-gcn-turbo"
