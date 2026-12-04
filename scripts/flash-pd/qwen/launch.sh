#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
用法：launch.sh [--dry-run] [--stop] {prefill0|prefill1|prefill2|decode|proxy} [baseline|combined]
      launch.sh [--dry-run] --stop all
三个独立 TP2 预填充副本轮询接入同一个 TP2 解码实例。默认 baseline。combined 仅修改 P。
QWEN_P6D2_D_MOE_CONFIG_DIR 为 decode 挂载 TP2 FP8 MoE 调优表。
P0/P1/P2/D/代理 HTTP：32851/32852/32853/32854/32855。物理卡对按 rocm-smi 编号 0–1/2–3/4–5/6–7。
EOF
}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dry=false
stop=false
while (( $# )); do
  case $1 in
    --dry-run) dry=true; shift ;;
    --stop) stop=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done
role=${1:-}
profile=${2:-baseline}
prefix=qwen38-vllm-p6d2
if (( $# < 1 || $# > 2 )) || [[ ! $profile =~ ^(baseline|combined)$ ]]; then usage >&2; exit 2; fi
case "$role" in
  all) if [[ $stop != true || $# != 1 ]]; then usage >&2; exit 2; fi ;;
  prefill[012]|decode|proxy) ;;
  *) usage >&2; exit 2 ;;
esac

# 同一归档内与原 4P4D 启动器串行检查；不同实验的模型进程仍各自运行。
if [[ $dry == false ]]; then
  exec 200>"$root/.qwen-pd-launch.lock"
  flock 200
fi
container=$prefix-$role
decode_tune_dir=${QWEN_P6D2_D_MOE_CONFIG_DIR:-}
if [[ $role == prefill* ]]; then container+=-$profile; fi
if [[ $role == decode && -n $decode_tune_dir ]]; then container+=-dmoe; fi

if [[ $stop == true ]]; then
  if [[ $role == all ]]; then
    names=("$prefix-proxy" "$prefix-decode" "$prefix-decode-dmoe")
    for p in 0 1 2; do
      for arm in baseline combined; do names+=("$prefix-prefill$p-$arm"); done
    done
  else
    names=("$container")
  fi
  for name in "${names[@]}"; do
    if [[ $dry == true ]]; then printf 'docker stop --time 120 %q\n' "$name"; continue; fi
    state=$(docker container ls -a --filter "name=^/$name$" --format '{{.State}}')
    [[ -n $state ]] || continue
    owner=$(docker inspect --format '{{index .Config.Labels "mi300x.qwen-p6d2.owner"}}' "$name")
    [[ $owner == "$prefix" ]] || { printf '停止操作遇到非本入口创建的容器：%s\n' "$name" >&2; exit 1; }
    case "$state" in running|restarting) docker stop --time 120 "$name" 200>&- ;; esac
  done
  exit 0
fi

image=sha256:9c723ee8076c2e9a523f0f2eba334798261e3b7c0f34d4b02009d77918891b49
model=Qwen3.8-Flash-Next-FP8
model_dir=${QWEN_MODEL_DIR:-/data/nvme0/weights/$model}
cache_dir=${QWEN_PD_CACHE_ROOT:-/data/nvme0/weights/.runtime-cache}/$container
args=(run -d --pull never --name "$container" --network host --log-driver local --log-opt max-size=100m
      --log-opt max-file=3 --label "mi300x.qwen-p6d2.owner=$prefix")
signature_files=()
if [[ $role == proxy ]]; then
  port=32855
  proxy=${PD_PROXY_SCRIPT:-"$root/../../vllm-gfx942/disagg_proxy_multiturn_sse_lf.py"}
  [[ -f $proxy ]] || { printf '找不到流式代理：%s\n' "$proxy" >&2; exit 1; }
  proxy=$(realpath -e -- "$proxy")
  signature_files+=("$(sha256sum -- "$proxy")")
  args+=(--entrypoint python3 -v "$proxy:/bench/proxy.py:ro" "$image" -u /bench/proxy.py
         --host 127.0.0.1 --port "$port"
         --prefiller-host 127.0.0.1 127.0.0.1 127.0.0.1 --prefiller-port 32851 32852 32853
         --decoder-host 127.0.0.1 --decoder-port 32854)
else
  env_args=()
  cli_args=()
  table='E=512,N=320,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[64,64].json'
  case "$role" in
    prefill0) physical=0,1; port=32851; side=32901 ;;
    prefill1) physical=2,3; port=32852; side=32921 ;;
    prefill2) physical=4,5; port=32853; side=32941 ;;
    decode)   physical=6,7; port=32854; side=32961 ;;
  esac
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
  if [[ $role == decode ]]; then
    kv_role=kv_consumer
    batch=8192
    if [[ -n $decode_tune_dir ]]; then
      decode_tune_dir=$(realpath -e -- "$decode_tune_dir")
      [[ -s $decode_tune_dir/$table ]] || { printf '缺少 Qwen TP2 解码调优表：%s/%s\n' "$decode_tune_dir" "$table" >&2; exit 1; }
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
      tune_dir=${QWEN_P6D2_MOE_CONFIG_DIR:-}
      if [[ -n $tune_dir ]]; then
        tune_dir=$(realpath -e -- "$tune_dir")
        # TP2 的专家局部宽度为320，精确表与 TP4 的 N=160 不同。
        [[ -s $tune_dir/$table ]] || { printf '缺少精确 Qwen TP2 调优表：%s/%s\n' "$tune_dir" "$table" >&2; exit 1; }
        signature_files+=("$(sha256sum -- "$tune_dir/$table")")
        env_args+=(-v "$tune_dir:/opt/qwen-tp2-moe:ro" -e VLLM_TUNED_CONFIG_FOLDER=/opt/qwen-tp2-moe)
      fi
    fi
  fi
  kv=$(printf '{"kv_connector":"NixlConnector","kv_role":"%s","kv_load_failure_policy":"fail","kv_buffer_device":"cuda","kv_connector_extra_config":{"backends":["UCX"],"ucx_backend_params":{"ucx_error_handling_mode":"none"}}}' "$kv_role")
  args+=(--entrypoint vllm --ipc host --pid host --ulimit memlock=-1
         --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined
         --label "mi300x.flash-pd.gpus=$physical" --label "mi300x.qwen-p6d2.hip=$hip"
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
         --tensor-parallel-size 2 --distributed-executor-backend mp
         --max-model-len 67584 --max-num-seqs 64 --gpu-memory-utilization 0.90
         --max-num-batched-tokens "$batch" --language-model-only --enable-prefix-caching
         --engram-config '{"cpu_offload":false}' --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
         --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
         --default-chat-template-kwargs '{"enable_thinking":false}' --enable-prompt-tokens-details
         --kv-transfer-config "$kv" "${cli_args[@]}")
fi

signature=$(printf '%s\0' "${args[@]}" "${signature_files[@]}" | sha256sum | cut -d ' ' -f 1)
command=(docker run --label "mi300x.qwen-p6d2.signature=$signature" "${args[@]:1}")
if [[ $dry == true ]]; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
state=$(docker container ls -a --filter "name=^/$container$" --format '{{.State}}')
if [[ -n $state ]]; then
  existing=$(docker inspect --format '{{index .Config.Labels "mi300x.qwen-p6d2.signature"}}' "$container")
  [[ $existing == "$signature" ]] || { printf '同名容器签名不同：%s\n' "$container" >&2; exit 1; }
  case "$state" in
    running) printf '容器已运行：%s\n' "$container"; exit 0 ;;
    exited|created) ;;
    *) printf '容器状态不允许启动：%s %s\n' "$container" "$state" >&2; exit 1 ;;
  esac
fi
ports=("$port")
if [[ $role != proxy ]]; then
  # NIXL 基址附近的两个 TP 秩各留一个端口。
  ports+=("$side" "$((side+1))")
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
