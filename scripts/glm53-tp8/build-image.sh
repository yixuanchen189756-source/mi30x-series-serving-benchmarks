#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base_digest=sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7
base=vllm/vllm-openai-rocm@"$base_digest"
if ! docker image inspect "$base" >/dev/null 2>&1; then
    if ! docker image inspect "$base_digest" >/dev/null 2>&1; then
        printf 'Load the pinned base image into Docker first: %s\n' "$base" >&2
        exit 1
    fi
    base=$base_digest
fi
base_id=$(docker image inspect -f '{{.Id}}' "$base")
DOCKER_BUILDKIT=0 docker build --network=none --pull=false \
    --build-arg "BASE_IMAGE=$base_id" -t glm53-tp8:0.34.0-repro "$here"
