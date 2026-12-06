#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
scripts=$(dirname -- "$here")
tested_image=sha256:58d9b9ee7c06da20c416788be70f924aa9da776e2f5ecf0ae008df9e5c2ee817
rebuilt_image=glm53-tp8:0.34.0-repro
port=${GLM53_BENCH_PORT:-33051}
model_name=GLM-5.3
endpoint="http://127.0.0.1:$port"
moe_sha=4b61ac7d1dc6e1200705f3a47785eaf04fadc4abb8b35cbcf1c3514eeb521607

server=(serve /model --served-model-name "$model_name"
    --host 127.0.0.1 --port "$port" --tensor-parallel-size 8
    --tokenizer-mode glm5_next --kv-cache-dtype fp8_e4m3 --linear-backend aiter --moe-backend aiter
    --tool-call-parser glm47 --reasoning-parser glm47 --enable-auto-tool-choice
    --gpu-memory-utilization 0.90 --max-model-len 202752
    --max-num-seqs 128 --max-num-batched-tokens 16384 --no-enable-prefix-caching)
runtime=(
    ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1
    HSA_ENABLE_IPC_MODE_LEGACY=0 HSA_NO_SCRATCH_RECLAIM=1
    NCCL_CUMEM_ENABLE=0 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo NCCL_DEBUG=WARN
    VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_ROCM_USE_AITER=1 VLLM_USE_RUST_FRONTEND=1 VLLM_NO_USAGE_STATS=1
    VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 VLLM_GLM53_TP_SHARDED_PREFILL_INDEXER=1
    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0
    VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=16 VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=256
    PYTORCH_ROCM_ARCH=gfx942 AITER_ROCM_ARCH=gfx942 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MAX_JOBS=16
    TRITON_CACHE_DIR=/root/.cache/triton TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor
    AITER_CONFIG_FMOE=/benchmark/active-moe.csv
    NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost)
client=(vllm bench serve --backend openai --base-url "$endpoint" --model "$model_name" --tokenizer /model
    --dataset-name random --random-input-len 8192 --random-output-len 1024 --random-range-ratio 0
    --random-prefix-len 0 --max-concurrency 128 --num-prompts 128 --request-rate inf --seed 0
    --num-warmups 1 --ignore-eos --disable-tqdm --save-result --save-detailed
    --result-dir /tmp --result-filename glm53-tp8.json)

if [[ $# == 1 && $1 == --plan ]]; then
    printf 'Serving command: vllm'
    printf ' %q' "${server[@]}"
    printf '\nWorkload:'
    printf ' %q' "${client[@]}"
    printf '\nSettings:\n%s\n' "${runtime[@]}"
    exit 0
fi
if [[ $# != 2 ]]; then
    printf 'Usage: bench.sh MODEL_DIR OUTPUT_ROOT | bench.sh --plan\n' >&2
    exit 2
fi
[[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 ))
model=$(realpath -- "$1")
[[ -s "$model/config.json" && -s "$model/model.safetensors.index.json" ]]
mkdir -p -- "$2"
output_root=$(realpath -- "$2")
exec 9>"${TMPDIR:-/tmp}/glm53-tp8-benchmark-$UID.lock"
flock -n 9
if [[ -n $(ss -H -ltn "sport = :$port") ]]; then
    printf 'Port %s is already in use.\n' "$port" >&2
    exit 1
fi
if ! rocm-smi --showmeminfo vram --json | jq -e '
    [.[] | .["VRAM Total Used Memory (B)"] | tonumber] |
    length == 8 and all(.[]; . < 1073741824)
' >/dev/null; then
    printf 'The benchmark needs eight idle MI300X GPUs.\n' >&2
    exit 1
fi
image=${GLM53_TP8_IMAGE:-$tested_image}
if [[ -z ${GLM53_TP8_IMAGE:-} ]] && ! docker image inspect "$image" >/dev/null 2>&1; then
    image=$rebuilt_image
fi
image=$(docker image inspect -f '{{.Id}}' "$image")
out=$(mktemp -d "$output_root/glm53-tp8.XXXXXXXX")
name="glm53-tp8-bench-${out##*.}"
printf 'Run directory: %s\n' "$out"
container_id=
finish() {
    local status=$?
    if [[ -n "$container_id" ]]; then
        docker stop --timeout 30 "$container_id" >/dev/null 2>&1 || true
        docker logs "$container_id" > "$out/server.log" 2>&1 || true
        docker inspect -f '{{json .State}}' "$container_id" > "$out/container-state.json" || true
        docker container rm "$container_id" >/dev/null 2>&1 || true
    fi
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Check source fingerprints and recreate the benchmark's byte-identical MoE
# table from the pinned AITER wheel. This construction runs without GPU access.
docker run --rm --pull never --network none --entrypoint sh "$image" -ec '
    cd /usr/local/lib/python3.12/dist-packages
    printf "%s\n" \
        "d239a8bc2b49f363a317aa628df4e27ad2e8856df26582c7abe6d0a3956aba7e  vllm/v1/attention/ops/rocm_aiter_mla_sparse.py" \
        "f960971caf92c3902c0b38cae2e97eaeece8627eda2eafccf40e8e98981b1ce5  vllm/distributed/device_communicators/quick_all_reduce.py" \
        "e7e312b4d08836da32bf399f3987f140a3de9b1fd15f14e00eb1c3160066e6fe  vllm/models/deepseek_v32/amd/rocm.py" \
       | sha256sum -c - >&2
    exec python3 -B -c "import sys; from pathlib import Path; from aiter.jit.core import AITER_CONFIGS; sys.stdout.buffer.write(Path(AITER_CONFIGS.AITER_CONFIG_FMOE_FILE).read_bytes())"
' > "$out/active-moe.csv"
printf '%s  %s\n' "$moe_sha" "$out/active-moe.csv" | sha256sum -c -
sha256sum "$model/config.json" "$model/model.safetensors.index.json" > "$out/model.sha256"

env_flags=()
for setting in "${runtime[@]}"; do
    env_flags+=(-e "$setting")
done
container_id=$(docker run -d --pull never --name "$name" --network host --ipc host \
    --device /dev/kfd --device /dev/dri --group-add video \
    --security-opt seccomp=unconfined --security-opt label=disable --cap-add SYS_PTRACE \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --mount "type=bind,source=$model,target=/model,readonly" \
    --mount "type=bind,source=$out/active-moe.csv,target=/benchmark/active-moe.csv,readonly" \
    "${env_flags[@]}" --entrypoint vllm "$image" "${server[@]}")
docker inspect "$name" | jq '.[0] | {Id,Image,Cmd:.Config.Cmd,StartedAt:.State.StartedAt,
    settings:[.Config.Env[] | select(startswith("VLLM_") or startswith("AITER_"))]}' > "$out/launch.json"

ready=0
end=$((SECONDS + 3600))
while (( SECONDS < end )); do
    if curl --noproxy '*' -fsS --max-time 2 "$endpoint/health" >/dev/null 2>&1; then
        ready=1
        break
    fi
    [[ $(docker inspect -f '{{.State.Status}}' "$name") == running ]] || break
    sleep 3
done
if (( !ready )); then
    printf 'The vLLM server failed to become ready. See %s/server.log.\n' "$out" >&2
    exit 1
fi
curl --noproxy '*' -fsS "$endpoint/version" > "$out/version.json"
version=$(jq -er '.version | select(. == "0.34.0")' "$out/version.json")
docker logs "$name" > "$out/startup.log" 2>&1
grep -Fq 'Using native HIP QuickReduce without FlyDSL initialization' "$out/startup.log"
grep -Eq "Using .*QUICK_REDUCE.* all-reduce backends .*group 'tp:0'" "$out/startup.log"
grep -Fq 'Custom quick allreduce: min size override = 16 MB' "$out/startup.log"

recall=(python3 -B "$here/check-recall.py" --version "$version" --colocated-port "$port" --timeout 120)
"${recall[@]}" --mode smoke --lengths 8192 8197 --output "$out/recall8k.json"
docker logs "$name" > "$out/after-short-gate.log" 2>&1
grep -F 'GLM-5.3 TP8 sharded prefill indexer active' "$out/after-short-gate.log" > "$out/sharded-dispatch.log"
for length in 8192 8197; do
    grep -F "GLM-5.3 TP8 sharded prefill probe rows=$length keys=$length" \
        "$out/after-short-gate.log" >> "$out/sharded-dispatch.log"
done
"${recall[@]}" --mode recall50k --output "$out/recall50k.json"

curl --noproxy '*' -fsS "$endpoint/metrics" > "$out/metrics-before.prom"
python3 -B "$scripts/flash-pd/sample-screen.py" --out "$out/runtime.jsonl" \
    --bench-summary "$out/result.json" --colocated-port "$port" --interval 1 \
    --gpu-collector "$scripts/collect_runtime.py" -- \
    timeout --signal=TERM --kill-after=15s 1800s docker exec -w /tmp "$name" "${client[@]}" \
    2>&1 | tee "$out/benchmark.log"
docker cp "$name:/tmp/glm53-tp8.json" "$out/result.json"
curl --noproxy '*' -fsS "$endpoint/metrics" > "$out/metrics-after.prom"
jq -e '
    .completed == 128 and .failed == 0 and .total_input_tokens == 1048576
    and .total_output_tokens == 131072
    and (.input_lens | length) == 128 and all(.input_lens[]; . == 8192)
    and (.output_lens | length) == 128 and all(.output_lens[]; . == 1024)
    and .output_throughput > 0
' "$out/result.json" >/dev/null
jq '{completed,failed,duration,output_throughput,total_input_tokens,total_output_tokens,
     median_ttft_ms,median_tpot_ms}' "$out/result.json" | tee "$out/comparison.json"
