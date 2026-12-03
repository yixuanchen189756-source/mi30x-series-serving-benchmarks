#!/usr/bin/env bash
# Build the benchmark's HIP IPC offset fix using the preconfigured Mooncake tree.
set -euo pipefail
[[ $# == 1 ]] || { echo 'Usage: build-mooncake.sh NEW_PYTHON_OVERLAY_DIRECTORY' >&2; exit 2; }
patches=$(cd "$(dirname "$0")/../patches" && pwd)
image=${MOONCAKE_BUILD_IMAGE:-rocm/sgl-dev@sha256:9c5b35eef1d68c86a986c5c489f79c3a0f4784ae8f6ecb2f5b0c3a3762b6c8e4}
dest=$(realpath -m "$1")
[[ ! -e $dest ]] || { echo "Destination exists: $dest" >&2; exit 1; }
mkdir -p "$(dirname "$dest")"
stage=$(mktemp -d "$(dirname "$dest")/.mooncake-build.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
docker run --rm --pull=never --network none \
    -v "$patches/mooncake-hip-offset.patch:/fix.patch:ro" -v "$stage:/out" \
    -e "JOBS=${BUILD_JOBS:-4}" -e "OUTPUT_UID=$(id -u)" -e "OUTPUT_GID=$(id -g)" \
    --entrypoint bash "$image" -euc '
      cd /sgl-workspace/Mooncake
      test "$(cat .git/HEAD)" = 78566d459c140956fd15606e102132b1acc83eec
      patch --batch --fuzz=0 -p1 < /fix.patch
      cmake --build build --target engine --parallel "$JOBS"
      mkdir -p /out/mooncake
      cp build/mooncake-integration/engine.cpython-312-x86_64-linux-gnu.so /out/mooncake/
      ln -s /opt/venv/lib/python3.12/site-packages/mooncake/libasio.so /out/mooncake/libasio.so
      printf "%s\n" "from pkgutil import extend_path" "__path__ = extend_path(__path__, __name__)" > /out/mooncake/__init__.py
      cd /out
      sha256sum mooncake/engine.*.so > engine.sha256
      chown -R "$OUTPUT_UID:$OUTPUT_GID" /out/mooncake /out/engine.sha256
    '
mv -T -- "$stage" "$dest"
