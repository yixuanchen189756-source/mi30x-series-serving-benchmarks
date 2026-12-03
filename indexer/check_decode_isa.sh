#!/usr/bin/env bash
set -euo pipefail
audit=$(cd "$(dirname "$0")" && pwd)
source_root=${SGLANG_SRC:?Set SGLANG_SRC to the patched SGLang source directory}
image=${SERVING_IMAGE:-sha256:84615bde43049c4380587b267b0163455c4916173535cb1c3574fc3e9f35abcf}
# No devices, no network, immutable image and source. Compiler caches use tmpfs.
exec docker run --rm --pull=never --network none --read-only \
  --tmpfs /tmp:exec --tmpfs /root/.cache:exec --tmpfs /root/.triton:exec \
  -e TRITON_CACHE_DIR=/tmp/triton -e TORCHINDUCTOR_CACHE_DIR=/tmp/torch \
  -e PYTHONPATH=/blog/python -e PYTHONDONTWRITEBYTECODE=1 -e GPU_ARCHS=gfx942 \
  -e HF_HUB_OFFLINE=1 -e SGLANG_PLUGINS=none -e AUDIT_IMAGE="$image" \
  -v "$source_root:/blog:ro" -v "${audit}/compile_decode.py:/audit.py:ro" \
  --entrypoint python3 "$image" /audit.py
