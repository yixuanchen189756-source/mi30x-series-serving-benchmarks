#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
print_only=false
decode_overflow=false
kcoder_c64=false
kcoder_native=false
cpu_kv_offload=false
mtp=0
while (( $# )); do
    case $1 in
        --dry-run) print_only=true; shift ;;
        --decode-overflow) decode_overflow=true; shift ;;
        --kcoder-c64) kcoder_c64=true; shift ;;
        --kcoder-native) kcoder_native=true; shift ;;
        --cpu-kv-offload) cpu_kv_offload=true; shift ;;
        --mtp)
            if [[ ! ${2:-} =~ ^[1-9][0-9]*$ ]]; then
                echo "--mtp requires a positive token count" >&2
                exit 2
            fi
            mtp=$2
            shift 2 ;;
        *) break ;;
    esac
done
role=${1:-}
profile=${2:-baseline}
if (( $# < 1 || $# > 2 )) || [[ ! $role =~ ^(prefill|decode|proxy)$ || ! $profile =~ ^(baseline|chunked|combined)$ ]]; then
    echo "Usage: $0 [--dry-run] [--mtp TOKENS] [--kcoder-c64 | --kcoder-native] [--cpu-kv-offload] [--decode-overflow] {prefill|decode|proxy} [baseline|chunked|combined]" >&2
    exit 2
fi
if $decode_overflow && [[ $role != proxy ]]; then
    echo "--decode-overflow applies to the proxy role." >&2
    exit 2
fi
if $cpu_kv_offload && { ! $kcoder_c64 || [[ $role == proxy ]]; }; then
    echo "--cpu-kv-offload requires --kcoder-c64 on a prefill or decode role." >&2
    exit 2
fi
if $kcoder_c64 && $kcoder_native; then
    echo "Select one KCoder serving profile." >&2
    exit 2
fi
if $kcoder_c64 || $kcoder_native; then
    if [[ $mtp != 0 && $mtp != 5 ]] || { (( $# == 2 )) && [[ $profile != combined ]]; }; then
        echo "The KCoder serving profiles use MTP5 and combined prefill." >&2
        exit 2
    fi
    mtp=5
    profile=combined
fi
pinned=sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7
image=${GLM_PD_IMAGE:-$pinned}
if [[ ${GLM_PD_VLLM:-0.34.0} != 0.34.0 || ${GLM_PD_UCX_ERROR_MODE:-none} != none ]]; then
    echo "This launcher uses vLLM 0.34.0 and native UCX error handling mode none." >&2
    exit 2
fi
cache_root=$(realpath -m -- "${GLM_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/flash-pd}")
model=GLM-5.3-Flash
p_port=${GLM_P_PORT:-32251}
d_port=${GLM_D_PORT:-32252}
proxy_port=${GLM_PROXY_PORT:-32250}
name=glm53-flash-vllm-pd-$role-v034-ucx-none
if [[ $mtp != 0 ]]; then name+=-mtp$mtp; fi
if $kcoder_c64; then name+=-kcoder-c64; fi
if $kcoder_native; then name+=-kcoder-native; fi
if $cpu_kv_offload; then name+=-cpu64-lazy; fi
if $decode_overflow; then name+=-overflow; fi
docker_args=(run -d --pull never --network host --log-driver local --log-opt max-size=100m --log-opt max-file=3)
tune_signature=()
qr_source=
if [[ $role == proxy ]]; then
    proxy=${PD_PROXY_SCRIPT:-"$here/../../vllm-gfx942/disagg_proxy_multiturn_sse_lf.py"}
    [[ -r $proxy ]] || { echo "Missing SSE proxy: $proxy" >&2; exit 1; }
    proxy_mounts=(-v "$(realpath -- "$proxy"):/bench/proxy.py:ro")
    proxy_args=()
    if $decode_overflow; then
        proxy_args+=(--decode-overflow)
        policy_dir=${GLM_PD_OVERFLOW_POLICY_DIR:-}
        if $kcoder_c64; then
            policy_dir=${policy_dir:-"$here/kcoder-c64/policy"}
        else
            policy_dir=${policy_dir:-"$here/production-policy"}
            name+=-production
        fi
        policy_dir=$(realpath -e -- "$policy_dir")
        [[ -r $policy_dir/config.json ]] || { echo "Missing overflow policy: $policy_dir/config.json" >&2; exit 1; }
        proxy_mounts+=(-v "$policy_dir:/bench/overflow-policy:ro")
        proxy_args+=(--overflow-config-file /bench/overflow-policy/config.json)
        name+=-live
    fi
    command=(docker "${docker_args[@]}" --name "$name" --entrypoint python3
        "${proxy_mounts[@]}" "$image" -u /bench/proxy.py
        --host 127.0.0.1 --port "$proxy_port" --prefiller-host 127.0.0.1 --prefiller-port "$p_port"
        --decoder-host 127.0.0.1 --decoder-port "$d_port" "${proxy_args[@]}")
else
    weights=$(realpath -m -- "${GLM_MODEL_DIR:-$PWD/GLM-5.3-Flash}")
    aiter_cache=$cache_root/aiter-4ddadc9b1b7b
    collective=(--disable-custom-all-reduce)
    media=(--language-model-only)
    max_model_len=67584
    max_num_seqs=64
    gpu_memory_utilization=0.90
    if $kcoder_native; then
        media=(--limit-mm-per-prompt '{"video":0}')
        max_model_len=262144
        max_num_seqs=${GLM_PD_KCODER_MAX_NUM_SEQS:-96}
        gpu_memory_utilization=0.95
        if [[ ! $max_num_seqs =~ ^[1-9][0-9]*$ ]]; then
            echo "GLM_PD_KCODER_MAX_NUM_SEQS must be a positive integer." >&2
            exit 2
        fi
        if [[ $max_num_seqs != 96 ]]; then name+=-seq$max_num_seqs; fi
    elif $kcoder_c64; then
        media=(--limit-mm-per-prompt '{"video":0}')
        max_model_len=294912
        max_num_seqs=96
        gpu_memory_utilization=0.975
    fi
    extra_env=(-e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0)
    extra_args=()
    table='E=288,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json'
    if [[ $mtp != 0 ]]; then
        spec=$(printf '{"method":"mtp","num_speculative_tokens":%s}' "$mtp")
        extra_args+=(--speculative-config "$spec")
    fi
    if [[ $role == prefill ]]; then
        devices=0,1,2,3; port=$p_port; side=${GLM_P_NIXL_PORT:-32351}
        kv_role=kv_producer; tokens=16384; name+=-$profile
        if [[ $profile != baseline ]]; then extra_args+=(--long-prefill-token-threshold 8192); fi
        if [[ $profile == combined ]]; then
            tokens=24576
            tune_dir=${GLM_PD_MOE_CONFIG_DIR-$here/../tables/glm-prefill}
            if [[ -n $tune_dir ]]; then
                tune_dir=$(realpath -e -- "$tune_dir")
                [[ -s "$tune_dir/$table" ]] || { echo "Missing GLM TP4 tune: $tune_dir/$table" >&2; exit 1; }
                extra_env+=(-v "$tune_dir:/opt/glm-pd-moe:ro" -e VLLM_TUNED_CONFIG_FOLDER=/opt/glm-pd-moe)
            fi
        fi
        extra_env+=(-e FLYDSL_FP8_MQA_LOGITS_VARIANT=mfma_r4_w4)
        quick=${GLM_PD_P_QUICKREDUCE_INT4:-0}
        dense=${GLM_PD_P_DENSE:-0}
        if $kcoder_native; then
            quick=0
            dense=0
        elif $kcoder_c64; then
            quick=1
            dense=0
            extra_args+=(--kv-cache-memory-bytes 98784247808)
        fi
        if [[ ! $quick =~ ^[01]$ || ! $dense =~ ^[01]$ ]]; then
            echo "GLM_PD_P_QUICKREDUCE_INT4 and GLM_PD_P_DENSE accept 0 or 1" >&2
            exit 2
        fi
        if [[ $quick == 1 ]]; then
            name+=-qrint4
            collective=()
            qr_source=$cache_root/quickreduce-4ddadc9b1b7b/quick_all_reduce.py
            qr_dest=/usr/local/lib/python3.12/dist-packages/vllm/distributed/device_communicators/quick_all_reduce.py
            qr_digest=9b4512195eaf7084f9d8532ed3c5efc39b43df5cc2c8d30cfda185c91c956b1b
            extra_env+=(-v "$qr_source:$qr_dest:ro" -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4
                -e VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=256 -e VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0)
            tune_signature+=("$qr_digest")
        fi
        if [[ $dense == 1 ]]; then
            name+=-dense
            dense_dir=$here/../tables/glm-prefill-dense
            dense_dest=/usr/local/lib/python3.12/dist-packages/aiter/ops/triton/configs/gfx942/triton/gemm/gemm_a8w8_blockscale
            for pair in N=1024-K=4096 N=4096-K=3072; do
                file=GEMM-A8W8_BLOCKSCALE-$pair.json
                src=$(realpath -e -- "$dense_dir/$file")
                tune_signature+=("$(sha256sum -- "$src")")
                extra_env+=(-v "$src:$dense_dest/$file:ro")
            done
        fi
    else
        devices=4,5,6,7; port=$d_port; side=${GLM_D_NIXL_PORT:-32361}
        kv_role=kv_consumer; tokens=8192
        tune_dir=${GLM_PD_D_MOE_CONFIG_DIR:-}
        if $kcoder_c64 || $kcoder_native; then
            tune_dir=${tune_dir:-"$here/../tables/glm-decode-mtp5"}
            collective=()
            name+=-d-custom
        fi
        if [[ -n $tune_dir ]]; then
            tune_dir=$(realpath -e -- "$tune_dir")
            [[ -s "$tune_dir/$table" ]] || { echo "Missing GLM TP4 decode tune: $tune_dir/$table" >&2; exit 1; }
            tune_signature+=("$(sha256sum -- "$tune_dir/$table")")
            name+=-dmoe
            extra_env+=(-v "$tune_dir:/opt/glm-d-moe:ro" -e VLLM_TUNED_CONFIG_FOLDER=/opt/glm-d-moe)
        fi
    fi
    # Keep one ROCr ordinal space across both NIXL ranks. vLLM pins workers via --device-ids.
    kv=$(printf '{"kv_connector":"NixlConnector","kv_role":"%s","kv_buffer_device":"cuda","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"ucx_backend_params":{"ucx_error_handling_mode":"none"}}}' "$kv_role")
    if $cpu_kv_offload; then
        cpu='{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":68719476736,"kv_offload_backend":"cpu","lazy_offload":true}}'
        kv=$(printf '{"kv_connector":"MultiConnector","kv_role":"%s","kv_buffer_device":"cuda","kv_load_failure_policy":"fail","kv_connector_extra_config":{"connectors":[%s,%s]}}' "$kv_role" "$kv" "$cpu")
    fi
    role_cache=$cache_root/$name
    command=(docker "${docker_args[@]}" --name "$name" --entrypoint vllm
        --ipc host --pid host --device /dev/kfd --device /dev/dri --group-add video
        --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit stack=67108864
        --label "mi300x.flash-pd.gpus=$devices"
        -v "$weights:/model:ro" -v "$role_cache:/root/.cache:rw"
        -v "$aiter_cache:/root/.cache/aiter-jit:rw"
        -e 'ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7' -e VLLM_SSM_CONV_STATE_LAYOUT=DS
        -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=0 -e VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
        -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_NO_USAGE_STATS=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600
        -e VLLM_HOST_IP=127.0.0.1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
        -e HSA_ENABLE_IPC_MODE_LEGACY=0 -e HSA_NO_SCRATCH_RECLAIM=1 -e NCCL_CUMEM_ENABLE=0
        -e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME=lo -e OMP_NUM_THREADS=4 -e MAX_JOBS=8
        -e AITER_JIT_DIR=/root/.cache/aiter-jit -e TRITON_CACHE_DIR=/root/.cache/triton
        -e TILELANG_CACHE_DIR=/root/.cache/tilelang -e AITER_ROCM_ARCH=gfx942 -e PYTORCH_ROCM_ARCH=gfx942
        -e 'UCX_TLS=self,sm,tcp,rocm_copy,rocm_ipc' -e UCX_RCACHE_MAX_UNRELEASED=1024 -e UCX_PROTO_INFO=y
        -e VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 -e "VLLM_NIXL_SIDE_CHANNEL_PORT=$side"
        "${extra_env[@]}" "$image" serve /model --served-model-name "$model" --host 127.0.0.1 --port "$port"
        --device-ids "$devices" --tensor-parallel-size 4 --distributed-executor-backend mp
        "${media[@]}" "${collective[@]}" --no-async-scheduling --enable-prefix-caching
        --max-model-len "$max_model_len" --max-num-seqs "$max_num_seqs" --max-num-batched-tokens "$tokens" "${extra_args[@]}"
        --gpu-memory-utilization "$gpu_memory_utilization" --compilation-config '{"custom_ops":["+silu_and_mul","+silu_and_mul_with_clamp"]}'
        --tool-call-parser glm47 --reasoning-parser glm47 --enable-auto-tool-choice --enable-prompt-tokens-details
        --kv-transfer-config "$kv")
fi
if "$print_only"; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
image_id=$(docker image inspect -f '{{.Id}}' "$image")
[[ $image_id == "$pinned" ]] || { echo "GLM requires the pinned vLLM 0.34.0 ROCm image: $pinned" >&2; exit 1; }
mkdir -p -- "$cache_root"
exec 200>"$cache_root/.glm-pd-launch.lock"
flock 200
if [[ -n $qr_source ]]; then
    if [[ ! -e $qr_source ]]; then
        mkdir -p -- "$(dirname -- "$qr_source")"
        staging=$(mktemp "$qr_source.XXXXXX")
        trap 'rm -f -- "$staging"' EXIT
        installer=$here/../../vllm-gfx942/install_quick_reduce_compat.py
        docker run --rm --pull never --network none --entrypoint sh -v "$installer:/install.py:ro" "$image" \
            -ec 'python3 /install.py >&2; cat "$1"' sh "$qr_dest" > "$staging"
        printf '%s  %s\n' "$qr_digest" "$staging" | sha256sum --check --status
        chmod 644 "$staging"
        mv -T -- "$staging" "$qr_source"
        trap - EXIT
    fi
    printf '%s  %s\n' "$qr_digest" "$qr_source" | sha256sum --check --status || {
        echo "Unexpected QuickReduce compatibility file: $qr_source" >&2; exit 1; }
fi
signature=$(printf '%s\0' "$image_id" "${command[@]}" "${tune_signature[@]}" | sha256sum | cut -d ' ' -f1)
state=$(docker ps -a --filter "name=^/$name$" --format '{{.State}}')
if [[ -n $state ]]; then
    previous=$(docker inspect -f '{{index .Config.Labels "mi300x.glm-pd.signature"}}' "$name")
    [[ $previous == "$signature" ]] || { echo "Container configuration differs: $name" >&2; exit 1; }
    case "$state" in
        running) echo "$name already running"; exit 0 ;;
        exited|created) ;;
        *) echo "Cannot start $name in state $state" >&2; exit 1 ;;
    esac
fi
check_ports=("$proxy_port")
if [[ $role != proxy ]]; then check_ports=("$port" "$side"); fi
listeners=$(ss -H -ltn)
for requested_port in "${check_ports[@]}"; do
    if awk -v port=":$requested_port" 'substr($4,length($4)-length(port)+1)==port{busy=1} END{exit !busy}' <<<"$listeners"; then
        echo "Port $requested_port is occupied" >&2; exit 1
    fi
done
if [[ $role != proxy ]]; then
    [[ -s "$weights/config.json" && -s "$weights/model.safetensors.index.json" ]] || { echo "Missing GLM checkpoint" >&2; exit 1; }
    busy=$(rocm-smi --showmeminfo vram --json | jq -r --arg devices "$devices" '
        . as $cards | $devices |split(",")[] as $gpu
        | ($cards["card" + $gpu]["VRAM Total Used Memory (B)"] | tonumber) as $used
        | select($used>1073741824) | "GPU \($gpu) is using \($used) bytes"')
    [[ -z $busy ]] || { echo "$busy" >&2; exit 1; }
    [[ -z $(docker ps -q --filter "label=mi300x.flash-pd.gpus=$devices") ]] || { echo "GPU group already allocated: $devices" >&2; exit 1; }
    if [[ ! -d $aiter_cache ]]; then
        seed=$(mktemp -d "$cache_root/.aiter-4ddadc9b1b7b.XXXXXX")
        trap 'rmdir "$seed" 2>/dev/null || true' EXIT
        docker run --rm --pull never --network none --user "$(id -u):$(id -g)" \
            -v "$seed:/seed:rw" --entrypoint sh "$image" -ec \
            'cp /usr/local/lib/python3.12/dist-packages/aiter/jit/*.so /seed/ && test -s /seed/module_aiter_core.so'
        mv -T -- "$seed" "$aiter_cache"
        trap - EXIT
    fi
    [[ -s "$aiter_cache/module_aiter_core.so" ]] || { echo "Incomplete AITER cache: $aiter_cache" >&2; exit 1; }
    mkdir -p -- "$role_cache"
fi
if [[ -n $state ]]; then
    docker start "$name" 200>&-
else
    docker run --label "mi300x.glm-pd.signature=$signature" "${command[@]:2}" 200>&-
fi
