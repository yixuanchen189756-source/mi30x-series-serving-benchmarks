#!/usr/bin/env bash
# Prepare a new source tree from the published SGLang H20 commit archive.
set -euo pipefail
[[ $# == 2 ]] || { echo 'Usage: prepare-sglang.sh COMMIT.tar.gz NEW_SOURCE_DIRECTORY' >&2; exit 2; }
patches=$(cd "$(dirname "$0")/../patches" && pwd)
archive=$(realpath "$1")
dest=$(realpath -m "$2")
[[ ! -e $dest ]] || { echo "Destination exists: $dest" >&2; exit 1; }
commit=b07c70112c175eb7ca3c157c7bbc7847cc398d7d
mkdir -p "$(dirname "$dest")"
stage=$(mktemp -d "$(dirname "$dest")/.sglang-prepare.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
tar -xzf "$archive" --directory "$stage" --no-same-owner -- "sglang-$commit"
cd "$stage/sglang-$commit"
patch --batch --fuzz=0 -p1 < "$patches/sglang-gfx942.patch"
sha256sum --quiet --check "$patches/sglang-patched.sha256"
mv -T -- "$stage/sglang-$commit" "$dest"
