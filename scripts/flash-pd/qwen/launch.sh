#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
用法：launch.sh [--kcoder-250k] [--decode-overflow] [--dry-run] [--stop] {prefill0|prefill1|prefill2|decode|proxy} [baseline|combined]
      launch.sh --p2d6 [--kcoder-250k] [--dry-run] [--stop] {prefill0|decode0|decode1|decode2|proxy} [baseline|combined]
      launch.sh --p4d4 [--kcoder-250k] [--decode-overflow] [--dry-run] {prefill|decode|proxy} [baseline|combined]
      launch.sh [--dry-run] --stop all
      launch.sh --p2d6 [--dry-run] --stop all
默认 6P2D、baseline。--p2d6 使用一个 TP2 P 和三个 TP2 D，默认 combined。combined 仅修改 P。
QWEN_P6D2_D_MOE_CONFIG_DIR 为 decode 挂载 TP2 FP8 MoE 调优表。
2P6D 的三个 D 默认使用仓库中的 TP2 MTP3 扩展表，QWEN_P2D6_D_MOE_CONFIG_DIR 可覆盖。
--kcoder-250k 使用 262144 token 原生上下文和 0.975 显存利用率。
--shared-ple 从 QWEN_PLE_SHARED_DIR 映射已构建的共享 CPU PLE 权重。
QWEN_P6D2_GPU_MEMORY_UTILIZATION、QWEN_P4D4_GPU_MEMORY_UTILIZATION 可调整对应布局的 P、D 显存利用率。
6P2D、2P6D 共用 HTTP 32851–32855。4P4D 使用 HTTP 32451–32453。
EOF
}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dry=false
stop=false
layout=p6d2
kcoder_250k=false
decode_overflow=false
shared_ple=false
while (( $# )); do
  case $1 in
    --dry-run) dry=true; shift ;;
    --stop) stop=true; shift ;;
    --p2d6) layout=p2d6; shift ;;
    --p4d4) layout=p4d4; shift ;;
    --kcoder-250k) kcoder_250k=true; shift ;;
    --decode-overflow) decode_overflow=true; shift ;;
    --shared-ple) shared_ple=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done
role=${1:-}
default_profile=baseline
if [[ $layout != p6d2 ]] || $kcoder_250k; then default_profile=combined; fi
profile=${2:-$default_profile}
prefix=qwen38-vllm-$layout
label=mi300x.qwen-$layout
if (( $# < 1 || $# > 2 )) || [[ ! $profile =~ ^(baseline|combined)$ ]]; then usage >&2; exit 2; fi
if $decode_overflow && [[ $role != proxy || $layout == p2d6 ]]; then usage >&2; exit 2; fi
case "$layout:$role" in
  *:all) if [[ $stop != true || $# != 1 ]]; then usage >&2; exit 2; fi ;;
  p6d2:prefill[012]|p6d2:decode|p2d6:prefill0|p2d6:decode[012]|p4d4:prefill|p4d4:decode|*:proxy) ;;
  *) usage >&2; exit 2 ;;
esac

# 同一归档内与原 4P4D 启动器串行检查；不同实验的模型进程仍各自运行。
if [[ $dry == false ]]; then
  exec 200>"$root/.qwen-pd-launch.lock"
  flock 200
fi
container=$prefix-$role
decode_tune_dir=${QWEN_P6D2_D_MOE_CONFIG_DIR:-}
prefill_tune_dir=${QWEN_P6D2_MOE_CONFIG_DIR:-}
if $kcoder_250k && [[ $layout == p6d2 ]]; then
  decode_tune_dir=${QWEN_P6D2_D_MOE_CONFIG_DIR-"$root/../tables/qwen-tp2-decode-mtp3-extended"}
fi
if [[ $layout == p2d6 ]]; then
  decode_tune_dir=${QWEN_P2D6_D_MOE_CONFIG_DIR-"$root/../tables/qwen-tp2-decode-mtp3-extended"}
  prefill_tune_dir=${QWEN_P2D6_MOE_CONFIG_DIR:-}
fi
if [[ $layout == p4d4 ]]; then
  decode_tune_dir=${QWEN_P4D4_D_MOE_CONFIG_DIR:-}
  prefill_tune_dir=${QWEN_P4D4_P_MOE_CONFIG_DIR-"$root/../tables/qwen-tp4-prefill"}
fi
if [[ $role == prefill* ]]; then container+=-$profile; fi
if [[ $role == decode* && -n $decode_tune_dir ]]; then container+=-dmoe; fi
if $kcoder_250k && [[ $role != proxy && $role != all ]]; then container+=-ctx262144; fi
if $shared_ple && [[ $role != proxy && $role != all ]]; then container+=-ple-shared; fi
if $decode_overflow; then container+=-overflow; fi

if [[ $stop == true ]]; then
  if [[ $role == all ]]; then
    names=("$prefix-proxy")
    if [[ $layout != p2d6 ]]; then names+=("$prefix-proxy-overflow"); fi
    if [[ $layout == p2d6 ]]; then
      prefill_roles=(prefill0)
      decode_roles=(decode0 decode1 decode2)
    elif [[ $layout == p4d4 ]]; then
      prefill_roles=(prefill)
      decode_roles=(decode)
    else
      prefill_roles=(prefill0 prefill1 prefill2)
      decode_roles=(decode)
    fi
    for d in "${decode_roles[@]}"; do
      names+=("$prefix-$d" "$prefix-$d-dmoe")
      names+=("$prefix-$d-ctx262144" "$prefix-$d-dmoe-ctx262144")
    done
    for p in "${prefill_roles[@]}"; do
      for arm in baseline combined; do
        names+=("$prefix-$p-$arm")
        names+=("$prefix-$p-$arm-ctx262144")
      done
    done
    for name in "${names[@]}"; do
      if [[ $name != "$prefix-proxy"* ]]; then names+=("$name-ple-shared"); fi
    done
  else
    names=("$container")
  fi
  for name in "${names[@]}"; do
    if [[ $dry == true ]]; then printf 'docker stop --time 120 %q\n' "$name"; continue; fi
    state=$(docker container ls -a --filter "name=^/$name$" --format '{{.State}}')
    [[ -n $state ]] || continue
    owner=$(docker inspect --format "{{index .Config.Labels \"$label.owner\"}}" "$name")
    [[ $owner == "$prefix" ]] || { printf '停止操作遇到非本入口创建的容器：%s\n' "$name" >&2; exit 1; }
    case "$state" in running|restarting) docker stop --time 120 "$name" 200>&- ;; esac
  done
  exit 0
fi

image=sha256:9c723ee8076c2e9a523f0f2eba334798261e3b7c0f34d4b02009d77918891b49
model=Qwen3.8-Flash-Next-FP8
model_dir=${QWEN_MODEL_DIR:-/data/nvme0/weights/$model}
cache_root=${QWEN_PD_CACHE_ROOT:-/data/nvme0/weights/.runtime-cache}
cache_dir=$cache_root/$container
args=(run -d --pull never --name "$container" --network host --log-driver local --log-opt max-size=100m
      --log-opt max-file=3 --label "$label.owner=$prefix")
signature_files=()
if [[ $role == proxy ]]; then
  port=32855
  if [[ $layout == p4d4 ]]; then port=32453; fi
  proxy=${PD_PROXY_SCRIPT:-"$root/../../vllm-gfx942/disagg_proxy_multiturn_sse_lf.py"}
  [[ -f $proxy ]] || { printf '找不到流式代理：%s\n' "$proxy" >&2; exit 1; }
  proxy=$(realpath -e -- "$proxy")
  signature_files+=("$(sha256sum -- "$proxy")")
  args+=(--entrypoint python3 -v "$proxy:/bench/proxy.py:ro")
  overflow_args=()
  if $decode_overflow; then
    if [[ $layout == p4d4 ]]; then
      policy_dir=${QWEN_P4D4_OVERFLOW_POLICY_DIR:-$root/p4d4-policy}
    else
      policy_dir=${QWEN_P6D2_OVERFLOW_POLICY_DIR:-$root/p6d2-policy}
    fi
    policy_dir=$(realpath -e -- "$policy_dir")
    [[ -r $policy_dir/config.json ]] || { printf '缺少调度策略文件：%s/config.json\n' "$policy_dir" >&2; exit 1; }
    args+=(-v "$policy_dir:/bench/overflow-policy:ro")
    overflow_args=(--decode-overflow --overflow-config-file /bench/overflow-policy/config.json)
  fi
  args+=("$image" -u /bench/proxy.py --host 127.0.0.1 --port "$port")
  if [[ $layout == p2d6 ]]; then
    args+=(--prefiller-host 127.0.0.1 --prefiller-port 32851
           --decoder-host 127.0.0.1 127.0.0.1 127.0.0.1 --decoder-port 32852 32853 32854)
  elif [[ $layout == p4d4 ]]; then
    args+=(--prefiller-host 127.0.0.1 --prefiller-port 32451
           --decoder-host 127.0.0.1 --decoder-port 32452)
  else
    args+=(--prefiller-host 127.0.0.1 127.0.0.1 127.0.0.1 --prefiller-port 32851 32852 32853
           --decoder-host 127.0.0.1 --decoder-port 32854)
  fi
  args+=("${overflow_args[@]}")
else
  env_args=()
  cli_args=()
  engram='{"cpu_offload":false}'
  if $shared_ple; then
    [[ -n ${QWEN_PLE_SHARED_DIR:-} ]] || { echo "Set QWEN_PLE_SHARED_DIR to the prepared table directory." >&2; exit 2; }
    shared_dir=$(realpath -e -- "$QWEN_PLE_SHARED_DIR")
    [[ -r $shared_dir/manifest.json && -w $shared_dir/table.fp8 ]] || {
      echo "The shared PLE cache requires a manifest and writable table mapping." >&2; exit 1; }
    installer=$root/install_shared_ple.py
    runtime=$root/shared_ple.py
    builder=$root/ple_shared_cache.py
    patch_material=$(sha256sum -- "$installer" "$runtime" "$builder")
    patch_digest=$(printf '%s\0' "$image" "$patch_material" | sha256sum | cut -d ' ' -f1)
    patch_dir=$cache_root/qwen-ple-patch-$patch_digest
    patched_layer=$patch_dir/ple_layer.py
    if [[ $dry == false ]]; then
      python3 -B - "$builder" "$shared_dir" "$model_dir" <<'PY'
from pathlib import Path
import runpy
import sys
load_cache = runpy.run_path(sys.argv[1])["load_cache"]
load_cache(Path(sys.argv[2]), Path(sys.argv[3]))
PY
      mkdir -p -- "$patch_dir"
      if [[ ! -s $patched_layer ]]; then
        staging=$(mktemp "$patch_dir/.ple_layer.py.XXXXXX")
        trap 'rm -f -- "$staging"' EXIT
        docker run --rm --pull never --network none --entrypoint python3 \
          -v "$installer:/bench/install_shared_ple.py:ro" "$image" /bench/install_shared_ple.py > "$staging"
        mv -T -- "$staging" "$patched_layer"
        trap - EXIT
      fi
    fi
    amd=/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/amd
    env_args+=(-v "$shared_dir:/bench/shared-ple:rw" -v "$patched_layer:$amd/ple_layer.py:ro"
      -v "$runtime:$amd/shared_ple.py:ro" -v "$builder:$amd/ple_shared_cache.py:ro"
      -e VLLM_QWEN_PLE_SHARED_DIR=/bench/shared-ple)
    signature_files+=("$patch_digest")
    engram='{"cpu_offload":true,"dp_shared_memory":false}'
  fi
  max_model_len=67584
  gpu_memory_utilization=0.90
  if $kcoder_250k; then
    max_model_len=262144
    gpu_memory_utilization=0.975
  fi
  memory_option=QWEN_${layout^^}_GPU_MEMORY_UTILIZATION
  gpu_memory_utilization=${!memory_option:-$gpu_memory_utilization}
  if [[ ! $gpu_memory_utilization =~ ^(0\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]]; then
    printf '%s 需要在 (0, 1] 内。\n' "$memory_option" >&2
    exit 2
  fi
  table='E=512,N=320,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[64,64].json'
  tp=2
  case "$layout:$role" in
    p4d4:prefill) physical=0,1,2,3; port=32451; side=32551; tp=4 ;;
    p4d4:decode)  physical=4,5,6,7; port=32452; side=32561; tp=4 ;;
    *:prefill0) physical=0,1; port=32851; side=32901 ;;
    *:prefill1|*:decode0) physical=2,3; port=32852; side=32921 ;;
    *:prefill2|*:decode1) physical=4,5; port=32853; side=32941 ;;
    *:decode|*:decode2)   physical=6,7; port=32854; side=32961 ;;
  esac
  if [[ $tp == 4 ]]; then
    table='E=512,N=160,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[32,32].json'
  fi
  # 这个节点 SMI 按 PCI 地址编号，ROCr 按 KFD GPU 节点编号。所有进程暴露同一组卡，以便 NIXL 使用 IPC。
  hip=$(python3 - "$physical" <<'PY'
from pathlib import Path
import sys
gpu_nodes = []
for node in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("[0-9]*"), key=lambda x: int(x.name)):
    if (node / "gpu_id").read_text().strip() == "0":
        continue
    props = dict(line.rstrip().split(" ", 1) for line in (node / "properties").read_text().splitlines() if " " in line)
    gpu_nodes.append((int(props["domain"]), int(props["location_id"])))
if len(gpu_nodes) != 8 or len(set(gpu_nodes)) != 8:
    raise SystemExit("Expected eight unique MI300X PCI functions in KFD topology")
ordered = sorted(gpu_nodes)
print(",".join(str(gpu_nodes.index(ordered[int(smi)])) for smi in sys.argv[1].split(",")))
PY
)
  if [[ $role == decode* ]]; then
    kv_role=kv_consumer
    batch=8192
    if [[ -n $decode_tune_dir ]]; then
      decode_tune_dir=$(realpath -e -- "$decode_tune_dir")
      [[ -s $decode_tune_dir/$table ]] || { printf '缺少 Qwen TP%s 解码调优表：%s/%s\n' "$tp" "$decode_tune_dir" "$table" >&2; exit 1; }
      signature_files+=("$(sha256sum -- "$decode_tune_dir/$table")")
      env_args+=(-v "$decode_tune_dir:/opt/qwen-d-moe:ro" -e VLLM_TUNED_CONFIG_FOLDER=/opt/qwen-d-moe)
    fi
  else
    kv_role=kv_producer
    batch=16384
    if [[ $profile == combined ]]; then
      batch=24576
      cli_args+=(--long-prefill-token-threshold 8192)
      env_args+=(-e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4
                 -e VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0
                 -e VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16
                 -e VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=256)
      tune_dir=$prefill_tune_dir
      if [[ -n $tune_dir ]]; then
        tune_dir=$(realpath -e -- "$tune_dir")
        [[ -s $tune_dir/$table ]] || { printf '缺少精确 Qwen TP%s 调优表：%s/%s\n' "$tp" "$tune_dir" "$table" >&2; exit 1; }
        signature_files+=("$(sha256sum -- "$tune_dir/$table")")
        env_args+=(-v "$tune_dir:/opt/qwen-tp$tp-moe:ro" -e "VLLM_TUNED_CONFIG_FOLDER=/opt/qwen-tp$tp-moe")
      fi
    fi
  fi
  kv=$(printf '{"kv_connector":"NixlConnector","kv_role":"%s","kv_load_failure_policy":"fail","kv_buffer_device":"cuda","kv_connector_extra_config":{"backends":["UCX"],"ucx_backend_params":{"ucx_error_handling_mode":"none"}}}' "$kv_role")
  args+=(--entrypoint vllm --ipc host --pid host --ulimit memlock=-1
         --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined
         --label "mi300x.flash-pd.gpus=$physical" --label "$label.hip=$hip"
         -v "$model_dir:/model:ro" -v "$cache_dir:/root/.cache:rw"
         -e "ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" -e VLLM_SSM_CONV_STATE_LAYOUT=DS
         -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1
         -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_HOST_IP=127.0.0.1
         -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=0 -e VLLM_ROCM_USE_AITER_CUSTOM_AR=0
         -e HSA_ENABLE_IPC_MODE_LEGACY=0 -e HSA_NO_SCRATCH_RECLAIM=1
         -e NCCL_CUMEM_ENABLE=0 -e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME=lo
         -e OMP_NUM_THREADS=4 -e MAX_JOBS=8 -e PYTORCH_ROCM_ARCH=gfx942 -e AITER_ROCM_ARCH=gfx942
         -e "UCX_TLS=self,sm,tcp,rocm_copy,rocm_ipc" -e UCX_RCACHE_MAX_UNRELEASED=1024
         -e UCX_PROTO_INFO=y -e VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 -e "VLLM_NIXL_SIDE_CHANNEL_PORT=$side"
         "${env_args[@]}" "$image" serve /model --served-model-name "$model"
         --host 127.0.0.1 --port "$port" --device-ids "$hip"
         --tensor-parallel-size "$tp" --distributed-executor-backend mp
         --max-model-len "$max_model_len" --max-num-seqs 64 --gpu-memory-utilization "$gpu_memory_utilization"
         --max-num-batched-tokens "$batch" --language-model-only --enable-prefix-caching
         --engram-config "$engram" --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
         --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
         --default-chat-template-kwargs '{"enable_thinking":false}' --enable-prompt-tokens-details
         --kv-transfer-config "$kv" "${cli_args[@]}")
fi

signature=$(printf '%s\0' "${args[@]}" "${signature_files[@]}" | sha256sum | cut -d ' ' -f 1)
command=(docker run --label "$label.signature=$signature" "${args[@]:1}")
if [[ $dry == true ]]; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
state=$(docker container ls -a --filter "name=^/$container$" --format '{{.State}}')
if [[ -n $state ]]; then
  existing=$(docker inspect --format "{{index .Config.Labels \"$label.signature\"}}" "$container")
  [[ $existing == "$signature" ]] || { printf '同名容器签名不同：%s\n' "$container" >&2; exit 1; }
  case "$state" in
    running) printf '容器已运行：%s\n' "$container"; exit 0 ;;
    exited|created) ;;
    *) printf '容器状态不允许启动：%s %s\n' "$container" "$state" >&2; exit 1 ;;
  esac
fi
if ! python3 - "$port" <<'PY'
import socket
import sys

with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", int(sys.argv[1])))
PY
then
  printf '无法绑定 HTTP 地址 127.0.0.1:%s\n' "$port" >&2
  exit 1
fi
ports=()
if [[ $role != proxy ]]; then
  for ((rank=0; rank<tp; rank++)); do ports+=("$((side+rank))"); done
fi
for p in "${ports[@]}"; do
  listener=$(ss -H -ltn "sport = :$p")
  [[ -z $listener ]] || { printf 'TCP 端口已占用：%s\n' "$p" >&2; exit 1; }
done
if [[ $role != proxy ]]; then
  [[ -s $model_dir/config.json ]] || { printf '找不到模型：%s\n' "$model_dir" >&2; exit 1; }
  live=$(docker ps --filter label=mi300x.flash-pd.gpus --format '{{.Names}} {{.Label "mi300x.flash-pd.gpus"}}')
  while read -r other reserved; do
    [[ -n $reserved ]] || continue
    for card in ${physical//,/ }; do
      if [[ ,$reserved, == *",$card,"* ]]; then printf 'GPU %s 已分配给 %s\n' "$card" "$other" >&2; exit 1; fi
    done
  done <<< "$live"
  busy=$(rocm-smi --showmeminfo vram --json | jq -r --arg devices "$physical" '
    . as $cards | $devices | split(",")[] as $idx
    | ($cards["card"+$idx]["VRAM Total Used Memory (B)"] | tonumber) as $used
    | select($used>1073741824) | "GPU \($idx) 已占用 \($used/1048576|floor) MiB"')
  [[ -z $busy ]] || { printf '%s\n' "$busy" >&2; exit 1; }
  mkdir -p -- "$cache_dir"
fi
if [[ -n $state ]]; then docker start "$container" 200>&-; else "${command[@]}" 200>&-; fi
