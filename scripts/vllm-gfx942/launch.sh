#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
role=${1:-}
prefix=${BENCH_NAME:-ds41-gfx942}
profile=${PD_PROFILE:-combined}
base_image=${BASE_IMAGE:-vllm/vllm-openai-rocm:v0.34.0@sha256:2a6642bc2e5a76f42145d816031dc518258902e22ebdf2b74f71ecf78a9f5574}
fp8_image=${FP8_IMAGE:-ds41-gfx942:fp8}
prefill_port=${PREFILL_PORT:-32051}
decode_port=${DECODE_PORT:-32052}
router_port=${ROUTER_PORT:-32053}
common=(run -d --pull never --network host --name "$prefix-$role" --log-driver local
        --log-opt max-size=100m --log-opt max-file=3)
case "$role" in
    proxy)
        proxy_args=()
        if [[ -n ${DS41_PD_OVERFLOW_POLICY_DIR:-} ]]; then
            policy_dir=$(realpath -e -- "$DS41_PD_OVERFLOW_POLICY_DIR")
            [[ -r $policy_dir/config.json ]] || { echo "Missing overflow policy: $policy_dir/config.json" >&2; exit 2; }
            common+=(-v "$policy_dir:/bench/overflow-policy:ro")
            proxy_args+=(--decode-overflow --overflow-config-file /bench/overflow-policy/config.json)
        fi
        exec docker "${common[@]}" --entrypoint python3 \
            -v "$here/disagg_proxy_multiturn_sse_lf.py:/bench/proxy.py:ro" \
            "$base_image" -u /bench/proxy.py --host 127.0.0.1 --port "$router_port" \
            --prefiller-host 127.0.0.1 --prefiller-port "$prefill_port" \
            --decoder-host 127.0.0.1 --decoder-port "$decode_port" "${proxy_args[@]}"
        ;;
    prefill) devices=${PREFILL_DEVICES:-0,1,2,3}; port=$prefill_port
            kv_role=kv_producer; side=${NIXL_PREFILL_PORT:-32151}; tokens=16384 ;;
    decode) devices=${DECODE_DEVICES:-4,5,6,7}; port=$decode_port
            kv_role=kv_consumer; side=${NIXL_DECODE_PORT:-32161}; tokens=8192 ;;
    *) echo "Usage: $0 {prefill|decode|proxy}" >&2
       echo "Set DS41_ENGRAM_SHARED_DIR to enable shared host Engram on P and D." >&2
       exit 2 ;;
esac
case "$profile" in baseline|threshold8192|combined) ;; *) echo "Unknown PD_PROFILE: $profile" >&2; exit 2 ;; esac
: "${MODEL_DIR:?Set MODEL_DIR to the local DeepSeek-V4.1-Flash-1017 checkpoint directory}"
[[ -f "$MODEL_DIR/config.json" ]] || { echo "Missing model config in $MODEL_DIR" >&2; exit 2; }
model_dir=$(realpath -- "$MODEL_DIR")
max_model_len=${DS41_MAX_MODEL_LEN:-67584}
[[ $max_model_len =~ ^[1-9][0-9]*$ ]] || { echo "DS41_MAX_MODEL_LEN requires a positive token count." >&2; exit 2; }
image=$fp8_image
swa=--no-swa-bounded-replay
extra_env=()
extra_args=()
if [[ "$profile" == combined ]]; then
    swa=--swa-bounded-replay
    if [[ "$role" == prefill ]]; then
        image=${QUICKREDUCE_IMAGE:-ds41-gfx942:fp8-quickreduce}
        tokens=${PREFILL_BATCH_TOKENS:-24576}
        tune_dir=${TUNED_CONFIG_DIR:-"$here/tuned"}
        [[ -d "$tune_dir" ]] || { echo "Missing tuning directory: $tune_dir" >&2; exit 2; }
        tune_dir=$(realpath -- "$tune_dir")
        extra_env+=(-v "$tune_dir:/opt/ds41-moe-configs:ro"
            -e VLLM_TUNED_CONFIG_FOLDER=/opt/ds41-moe-configs
            -e FLYDSL_FP8_MQA_LOGITS_VARIANT=mfma_r4_w4
            -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4
            -e VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=256
            -e VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0)
    fi
fi
if [[ "$role" == prefill && "$profile" != baseline ]]; then
    extra_args+=(--long-prefill-token-threshold 8192)
fi
if [[ "$role" == decode && -n ${DECODE_TUNED_CONFIG_DIR:-} ]]; then
    tune_dir=$(realpath -e -- "$DECODE_TUNED_CONFIG_DIR")
    [[ -d "$tune_dir" ]] || { echo "Missing decode tuning directory: $tune_dir" >&2; exit 2; }
    extra_env+=(-v "$tune_dir:/opt/ds41-decode-moe:ro"
        -e VLLM_TUNED_CONFIG_FOLDER=/opt/ds41-decode-moe)
fi
cache_root=${CACHE_ROOT:-"${XDG_CACHE_HOME:-$HOME/.cache}/ds41-gfx942"}
image_id=$(docker image inspect --format '{{.Id}}' "$image")
role_cache=$cache_root/$prefix-$role
aiter_cache=$cache_root/aiter-${image_id:7:12}
mkdir -p -- "$role_cache" "$aiter_cache"
role_cache=$(realpath -- "$role_cache")
aiter_cache=$(realpath -- "$aiter_cache")
engram_config='{"cpu_offload":true}'
if [[ -n ${DS41_ENGRAM_SHARED_DIR:-} ]]; then
    shared_dir=$(realpath -e -- "$DS41_ENGRAM_SHARED_DIR")
    builder=$here/engram_shared_cache.py
    runtime=$here/shared_engram.py
    installer=$here/install_shared_engram.py
    python3 -B - "$builder" "$shared_dir" "$model_dir" <<'PY'
from pathlib import Path
import runpy
import sys

load_cache = runpy.run_path(sys.argv[1])["load_cache"]
load_cache(Path(sys.argv[2]), Path(sys.argv[3]))
PY
    patch_material=$(sha256sum -- "$builder" "$runtime" "$installer")
    patch_digest=$(printf '%s\0' "$image_id" "$patch_material" | sha256sum | cut -d ' ' -f 1)
    patch_dir=$(realpath -m -- "$cache_root/shared-engram-$patch_digest")
    patched_engram=$patch_dir/engram.py
    mkdir -p -- "$patch_dir"
    if [[ ! -s $patched_engram ]]; then
        staging=$(mktemp "$patch_dir/.engram.py.XXXXXX")
        trap 'rm -f -- "$staging"' EXIT
        docker run --rm --pull never --network none --entrypoint python3 \
            -v "$installer:/bench/install_shared_engram.py:ro" \
            "$image_id" /bench/install_shared_engram.py > "$staging"
        mv -T -- "$staging" "$patched_engram"
        trap - EXIT
    fi
    amd=/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v41/amd
    extra_env+=(-v "$shared_dir:/bench/shared-engram:rw"
        -v "$patched_engram:$amd/engram.py:ro"
        -v "$runtime:$amd/shared_engram.py:ro"
        -v "$builder:$amd/engram_shared_cache.py:ro"
        -e VLLM_DSV41_ENGRAM_SHARED_DIR=/bench/shared-engram)
    engram_config='{"cpu_offload":true,"dp_shared_memory":false}'
    image=$image_id
fi
kv_config=$(printf '{"kv_connector":"NixlConnector","kv_role":"%s","kv_load_failure_policy":"fail","kv_buffer_device":"cuda","kv_connector_extra_config":{"backends":["UCX"],"ucx_backend_params":{"ucx_error_handling_mode":"none"}}}' "$kv_role")
exec docker "${common[@]}" --ipc host --pid host --device /dev/kfd --device /dev/dri --group-add video \
    --security-opt seccomp=unconfined --ulimit memlock=-1 --entrypoint vllm \
    -v "$model_dir:/model:ro" -v "$role_cache:/root/.cache" -v "$aiter_cache:/root/.cache/aiter-jit" \
    -e PD_EXPERT_FP8=1 -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 \
    -e "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_HOST_IP=127.0.0.1 \
    -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
    -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1 -e AITER_TRITON_LOG_LEVEL=ERROR \
    -e HSA_ENABLE_IPC_MODE_LEGACY=0 -e HSA_NO_SCRATCH_RECLAIM=1 -e HIP_FORCE_DEV_KERNARG=1 \
    -e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME=lo -e NCCL_CUMEM_ENABLE=0 -e NCCL_DEBUG=INFO \
    -e TRITON_CACHE_DIR=/root/.cache/triton -e AITER_JIT_DIR=/root/.cache/aiter-jit \
    -e PYTORCH_ROCM_ARCH=gfx942 -e AITER_ROCM_ARCH=gfx942 -e OMP_NUM_THREADS=4 -e MAX_JOBS=8 \
    -e UCX_TLS=self,sm,tcp,rocm_copy,rocm_ipc -e UCX_RCACHE_MAX_UNRELEASED=1024 \
    -e UCX_LOG_LEVEL=warn -e UCX_PROTO_INFO=n -e VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 \
    -e "VLLM_NIXL_SIDE_CHANNEL_PORT=$side" "${extra_env[@]}" "$image" \
    serve /model --served-model-name DeepSeek-V4.1-Flash-1017 ds41 --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 4 --device-ids "$devices" --distributed-executor-backend mp \
    --max-model-len "$max_model_len" --max-num-seqs 64 --max-num-batched-tokens "$tokens" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" --language-model-only --enable-prefix-caching \
    --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --moe-backend aiter \
    --enable-auto-tool-choice --tool-call-parser deepseek_v41 --default-chat-template-kwargs '{"thinking":false}' \
    --engram-config "$engram_config" --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    "$swa" --no-async-scheduling --enable-prompt-tokens-details \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}' \
    --kv-transfer-config "$kv_config" "${extra_args[@]}"
