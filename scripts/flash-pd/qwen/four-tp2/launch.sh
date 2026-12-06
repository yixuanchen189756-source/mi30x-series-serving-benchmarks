#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
existing=$(dirname -- "$here")
image=sha256:9c723ee8076c2e9a523f0f2eba334798261e3b7c0f34d4b02009d77918891b49
model=Qwen3.8-Flash-Next-FP8
shared_dir=$(realpath -m -- "${QWEN_PLE_SHARED_DIR:-/dev/shm/qwen38-fp8-shared-ple-v1}")
cache_root=$(realpath -m -- "${QWEN_TP2_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/qwen38-mi300x-tp2}")
state_root=$(realpath -m -- "${QWEN_TP2_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/qwen38-mi300x-tp2}")
amd=/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd
prefix=qwen38-mi300x-tp2-shared-ple
profile=${QWEN_TP2_PROFILE:-triton}
quick_reduce=()
verify_flags=()
case "$profile" in
    triton) ;;
    triton-int4)
        prefix+=-int4
        quick_reduce=(
            -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4
            -e VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0
            -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16
            -e VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=256
            -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB=16384
        )
        verify_flags=(--require-int4)
        ;;
    *) printf 'QWEN_TP2_PROFILE must be triton or triton-int4.\n' >&2; exit 2 ;;
esac
ports=(33351 33352 33353 33354)
physical=(0,1 2,3 4,5 6,7)
material=$(sha256sum -- "$existing/install_shared_ple.py" "$existing/shared_ple.py" "$existing/ple_shared_cache.py")
patch_digest=$(printf '%s\0' "$image" "$material" | sha256sum | cut -d ' ' -f 1)
patch_dir="$cache_root/qwen-ple-patch-$patch_digest"
patch="$patch_dir/ple_layer.py"

case "${1:-}" in
    --plan|--prepare|--start|--verify) [[ $# == 1 ]] ;;
    -h|--help) printf 'Usage: %s --plan|--prepare|--start|--verify\n' "$0"; exit ;;
    *) printf 'Usage: %s --plan|--prepare|--start|--verify\n' "$0" >&2; exit 2 ;;
esac

if [[ $1 == --verify ]]; then
    exec python3 -B "$here/verify-shared-ple.py" "$shared_dir" "$prefix" "${ports[@]}" "${verify_flags[@]}"
fi

weights=$(realpath -m -- "${QWEN_MODEL_DIR:-$PWD/$model}")
if [[ $1 != --plan && ! -s $weights/model.safetensors.index.json ]]; then
    printf 'Set QWEN_MODEL_DIR to a readable Qwen FP8 checkpoint: %s\n' "$weights" >&2
    exit 1
fi

prepare() {
    python3 -B "$existing/ple_shared_cache.py" --model-dir "$weights" --out-dir "$shared_dir"
    python3 -B - "$existing/ple_shared_cache.py" "$shared_dir" "$weights" <<'PY'
from pathlib import Path
from runpy import run_path
import os
import sys

load_cache = run_path(sys.argv[1])["load_cache"]
cache_dir, weights = map(Path, sys.argv[2:])
manifest = load_cache(cache_dir, weights)
rows, columns = manifest["rows"], manifest["columns"]
if rows % 2 or (rows // 2) % 128 or columns != 160:
    raise ValueError("Checkpoint geometry does not fit the Qwen TP2 PLE layout.")
shard_bytes = rows // 2 * columns
if shard_bytes % os.sysconf("SC_PAGE_SIZE"):
    raise ValueError("The TP2 PLE shard does not start on a host page boundary.")
info = (cache_dir / "table.fp8").stat()
print(f"Shared PLE device:inode {info.st_dev}:{info.st_ino}; "
      f"TP2 shard {rows // 2} rows, {shard_bytes} bytes")
PY
    mkdir -p -- "$patch_dir"
    if [[ ! -s $patch ]]; then
        local staging
        staging=$(mktemp "$patch_dir/.ple_layer.py.XXXXXXXX")
        if docker run --rm --pull never --network none --entrypoint python3 \
            -v "$existing/install_shared_ple.py:/bench/install_shared_ple.py:ro" \
            "$image" /bench/install_shared_ple.py > "$staging"; then
            mv -T -- "$staging" "$patch"
        else
            rm -- "$staging"
            return 1
        fi
    fi
}

if [[ $1 == --prepare ]]; then
    mkdir -p -- "$state_root"
    exec 9>"$state_root/launch.lock"
    flock 9
    prepare
    exit
fi

read -r -a hip <<< "$(python3 -B - <<'PY'
from pathlib import Path

nodes = []
for node in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("[0-9]*"),
                   key=lambda path: int(path.name)):
    if int((node / "gpu_id").read_text()) == 0:
        continue
    props = dict(line.split(maxsplit=1)
                 for line in (node / "properties").read_text().splitlines() if line)
    nodes.append((int(props["domain"]), int(props["location_id"])))
if len(nodes) != 8 or len(set(nodes)) != 8:
    raise SystemExit("Expected eight distinct GPU PCI functions in KFD topology")
pci_ordinals = [nodes.index(pci) for pci in sorted(nodes)]
print(*(f"{pci_ordinals[i]},{pci_ordinals[i+1]}" for i in (0, 2, 4, 6)))
PY
)"
[[ ${#hip[@]} == 4 ]]

build_command() {
    local i=$1
    local name="${prefix}-$i"
    local cache="$cache_root/$name"
    command=(docker run -d --pull never --name "$name" --network host --ipc host --pid host
        --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined
        --ulimit memlock=-1 --ulimit stack=67108864
        --log-driver local --log-opt max-size=100m --log-opt max-file=3
        --label "mi300x.flash-pd.gpus=${physical[i]}" --label "mi300x.qwen-tp2.hip=${hip[i]}"
        -v "$weights:/model:ro" -v "$cache:/root/.cache:rw"
        -v "$shared_dir:/bench/shared-ple:rw" -v "$patch:$amd/ple_layer.py:ro"
        -v "$existing/shared_ple.py:$amd/shared_ple.py:ro"
        -v "$existing/ple_shared_cache.py:$amd/ple_shared_cache.py:ro"
        -e VLLM_QWEN_PLE_SHARED_DIR=/bench/shared-ple
        -e ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e VLLM_SSM_CONV_STATE_LAYOUT=DS
        -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=0 -e VLLM_ROCM_USE_AITER_CUSTOM_AR=0
        -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_NO_USAGE_STATS=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600
        -e VLLM_HOST_IP=127.0.0.1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
        -e HSA_ENABLE_IPC_MODE_LEGACY=0 -e HSA_NO_SCRATCH_RECLAIM=1
        -e NCCL_CUMEM_ENABLE=0 -e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME=lo
        -e OMP_NUM_THREADS=4 -e MAX_JOBS=8 -e PYTORCH_ROCM_ARCH=gfx942 -e AITER_ROCM_ARCH=gfx942
        "${quick_reduce[@]}"
        --entrypoint vllm "$image" serve /model --served-model-name "$model"
        --host 127.0.0.1 --port "${ports[i]}" --device-ids "${hip[i]}"
        --tensor-parallel-size 2 --distributed-executor-backend mp
        --max-model-len 262144 --max-num-seqs 32 --gpu-memory-utilization 0.90
        --max-num-batched-tokens 32768 --long-prefill-token-threshold 8192 --prefill-schedule-interval 16
        --language-model-only --enable-prefix-caching --enable-prompt-tokens-details
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}'
        --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
        --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3)
    signature=$(printf '%s\0' "${command[@]}" "$patch_digest" | sha256sum | cut -d ' ' -f 1)
    command=(docker run --label "mi300x.qwen-tp2.signature=$signature" "${command[@]:2}")
}

if [[ $1 == --plan ]]; then
    for i in "${!ports[@]}"; do
        build_command "$i"
        printf '%q ' "${command[@]}"
        printf '\n'
    done
    exit
fi

mkdir -p -- "$state_root"
exec 9>"$state_root/launch.lock"
flock -n 9
[[ $(docker image inspect -f '{{.Id}}' "$image") == "$image" ]]
prepare

# Preflight all four groups before starting any replica. Existing replicas with
# the same signature can be reused, without interrupting successful workers.
vram=$(rocm-smi --showmeminfo vram --json)
for i in "${!ports[@]}"; do
    name="$prefix-$i"
    build_command "$i"
    if docker container inspect "$name" >/dev/null 2>&1; then
        [[ $(docker inspect -f '{{index .Config.Labels "mi300x.qwen-tp2.signature"}}' "$name") == "$signature" ]]
        state=$(docker inspect -f '{{.State.Status}}' "$name")
        case $state in
            running) continue ;;
            exited|created) ;;
            *) printf '%s has unexpected state %s\n' "$name" "$state" >&2; exit 1 ;;
        esac
    fi
    if [[ -n $(ss -H -ltn "sport = :${ports[i]}") ]]; then
        printf 'Port %s is already in use.\n' "${ports[i]}" >&2
        exit 1
    fi
    jq -e --arg devices "${physical[i]}" '
        . as $cards | $devices | split(",")
        | all(.[]; ($cards["card" + .]["VRAM Total Used Memory (B)"] | tonumber) < 1073741824)
    ' <<< "$vram" >/dev/null || { printf 'GPUs %s in use\n' "${physical[i]}" >&2; exit 1; }
done

for i in "${!ports[@]}"; do
    name="$prefix-$i"
    if docker container inspect "$name" >/dev/null 2>&1; then
        if [[ $(docker inspect -f '{{.State.Status}}' "$name") != running ]]; then
            docker start "$name" 9>&-
        fi
    else
        mkdir -p -- "$cache_root/$name"
        build_command "$i"
        "${command[@]}" 9>&-
    fi
    printf '%s: http://127.0.0.1:%s/v1; SMI=%s ROCr=%s\n' "$name" "${ports[i]}" "${physical[i]}" "${hip[i]}"
done
