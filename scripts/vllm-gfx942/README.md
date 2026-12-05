# DeepSeek-V4.1-Flash-1017 on 8× MI300X with vLLM

The prefill worker uses GPUs 0–3 and the decode worker uses GPUs 4–7. Both run TP4/EP1, dynamic W8A8 Triton routed experts for the target and the five-token DSpark draft, and NIXL with UCX on a single host. The loader converts the checkpoint's MXFP4 expert weights to E4M3FNUZ with a 64×64 FP32 scale grid on each TP rank. An HF-compatible checkpoint directory, ROCm-compatible host driver and Docker access to the eight gfx942 devices are required.

## Build and run

Run the commands from this directory. The base is the official Linux amd64 manifest for `vllm/vllm-openai-rocm:v0.34.0`, pinned in the Dockerfile. Its tag index digest was `sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1`. The measured package versions were vLLM 0.34.0+rocm100, PyTorch 2.13.0+rocm10.0.0, AITER 0.1.28.post1 and FlyDSL 0.4.2.

```bash
export BASE_IMAGE='vllm/vllm-openai-rocm:v0.34.0@sha256:2a6642bc2e5a76f42145d816031dc518258902e22ebdf2b74f71ecf78a9f5574'
docker pull "$BASE_IMAGE"
docker build --network=none --build-arg BASE_IMAGE="$BASE_IMAGE" -f Dockerfile.fp8 -t ds41-gfx942:fp8 .
docker build --network=none -f Dockerfile.quickreduce -t ds41-gfx942:fp8-quickreduce .

export MODEL_DIR=/absolute/path/to/DeepSeek-V4.1-Flash-1017
export PD_PROFILE=combined
bash launch.sh prefill
bash launch.sh decode
bash launch.sh proxy
for port in 32051 32052; do
    curl --noproxy '*' --retry 720 --retry-delay 5 --retry-all-errors --max-time 10 -fsS "http://127.0.0.1:$port/health"
done
```

| `PD_PROFILE` | P batch token budget | P long-request cap per step | Both workers | Prefill extras |
|---|---:|---:|---|---|
| `baseline` | 16,384 | vLLM default | SWA bounded replay off | Stock auto-selected indexer and MoE configuration |
| `threshold8192` | 16,384 | 8,192 | SWA bounded replay off | Same as baseline |
| `combined` (default) | 24,576 | 8,192 | SWA bounded replay on | FlyDSL indexer variant `mfma_r4_w4`, INT4 QuickReduce for eligible BF16 payloads, measured target MoE configuration |

D keeps an 8,192-token budget in every profile. Both workers retain 64 sequence slots, a 67,584-token context and full decode graph capture. The combined P uses the QuickReduce compatibility image. D uses the FP8 image in all profiles. The compatibility patch runs the four-rank INT4 warmup via the bundled public AITER API. QuickReduce has a 256 MiB payload ceiling. INT4 communication changes the reduction's numerical precision.

`CACHE_ROOT` controls the host JIT cache directory. The worker images are configurable via `FP8_IMAGE` and `QUICKREDUCE_IMAGE`. `BENCH_NAME` controls the container-name prefix. `PREFILL_DEVICES` and `DECODE_DEVICES` accept four visible device ordinals each. Endpoint and side-channel ports are configurable via `PREFILL_PORT`, `DECODE_PORT`, `ROUTER_PORT`, `NIXL_PREFILL_PORT` and `NIXL_DECODE_PORT`. If ports change, pass the corresponding `--*-port` arguments to the clients. `PREFILL_BATCH_TOKENS` overrides the combined P budget and `TUNED_CONFIG_DIR` overrides its read-only tune directory. Override `GPU_MEMORY_UTILIZATION` to change the measured default of 0.90.

## Share the Engram tables between P and D

Both roles can map the same CPU backing files for the layer 1 and layer 14 embeddings. The 1017 checkpoint uses about 188.83 GiB for the two FP8 tables and their E8M0 scales. Each TP worker pins its own row ranges and reads them through the ROCm GPU view. The four backing files hold one physical copy across both roles.

With `MODEL_DIR` set as above, reserve at least 189 GiB of free tmpfs space and build the cache before starting either worker. The following settings reproduce the serving configuration for the 64-user KCoder run.

```bash
export BENCH_NAME=ds41-kcoder
export PD_PROFILE=combined DS41_MAX_MODEL_LEN=262144 GPU_MEMORY_UTILIZATION=0.95
export DECODE_TUNED_CONFIG_DIR="$PWD/decode-tuned"
export DS41_ENGRAM_SHARED_DIR=/dev/shm/ds41-1017-shared-engram
export DS41_PD_OVERFLOW_POLICY_DIR="$PWD/results/kcoder-policy"
mkdir -p "$DS41_PD_OVERFLOW_POLICY_DIR"
cat > "$DS41_PD_OVERFLOW_POLICY_DIR/config.json" <<'JSON'
{
  "max_local": 16,
  "d_running": 48,
  "d_waiting": 0,
  "d_kv_high": 0.90,
  "d_kv_low": 0.85,
  "p_kv_limit": 0.65,
  "p_kv_reserve": 0.03
}
JSON
python3 engram_shared_cache.py --model-dir "$MODEL_DIR" --inspect
python3 engram_shared_cache.py --model-dir "$MODEL_DIR" --out-dir "$DS41_ENGRAM_SHARED_DIR"
bash launch.sh prefill
bash launch.sh decode
bash launch.sh proxy
```

Use the same cache directory for both workers. The launcher verifies the checkpoint and vLLM source before applying the ROCm hook. Compare the layer and file inode in the shared mapping logs across P and D, then run the transfer and recall checks below.

For the 32-user run, atomically replace `config.json` within the same mounted directory with `max_local` set to 8, `d_running` set to 24 and `p_kv_reserve` set to 0.05. Check the new policy revision at the proxy's `/health` endpoint before starting fresh KCoder sessions. The proxy can assign local decode to P when D is under pressure and P has sufficient headroom. See the [long-context report](../../reports/vllm-mi300x-deepseek-kcoder-shared-engram-20261205.md) for the workload, observed routing and stop conditions.

## Validate the services and reproduce the workload

Run each command separately with both workers idle at the start. The checks attribute metrics deltas to the requests they issue. The clients use Python's standard library and connect to localhost directly.

```bash
mkdir -p results
python3 check-pd.py --output results/transfer.json
python3 bench-match-200.py --validate-only
python3 bench-match-200.py --out-dir results/combined-c64
python3 check-50k-recall.py --prefill-backoff 1 --output results/recall.json
python3 check-real-chat.py --concurrency 16 --output results/real-chat.json
```

Use `--prefill-backoff 0` for the 50k recall check with `baseline` or `threshold8192`. In the combined configuration NIXL leaves the last prefill token to the decoder for bounded replay. The transfer check verifies P/D counters, positive NIXL bytes and cold external KV use. The recall check uses exactly 50,000 input IDs and tests both cold and warm requests. The real-chat check grades 20 application-style prompts sent through the chat endpoint.

The exact-200 runner regenerates 200 distinct synthetic prompts of 50,000 IDs from the archived random-IDs manifest, verifies each little-endian uint32 SHA-256, and requests precisely 5,000 generated tokens at client concurrency 64. It warms the first input with 32 output tokens, uses a fresh cache salt shared by that run, and validates output IDs, usage, finish reason and SSE completion. It reports batch output throughput only for a complete verified batch. Use a fresh output directory for each run. The manifest SHA-256 is `5af80706c3bc3e23ae0fb6b7b64390ef8e5021aefc6d1b676ec1266493e9a8d1`; its contents are fingerprint metadata and generic original benchmark arguments.

## Optional kernel tuning

The exact target tune measured for `E=384,N=576,block_shape=[64,64]` is included under `tuned/`. The three-layer draft used the upstream heuristic. To repeat the target microbenchmark on one idle MI300X, use a fresh output directory. It times synthetic routed GEMMs and expert alignment. The end-to-end runner measures their effect on serving.

```bash
mkdir -p tune-out
docker run --rm --ipc=host --device /dev/kfd --device /dev/dri --group-add video \
  -e ROCR_VISIBLE_DEVICES=0 -v "$PWD/tuning:/work:ro" -v "$PWD/tune-out:/out" \
  --entrypoint python3 ds41-gfx942:fp8 /work/tune.py --rows 8192 16384 24576 --out /out
```

The December 4 decode test adds two tables under `decode-tuned/`. The target has 384 experts and DSpark has 128. The tables cover TP4/EP1 with a 576-wide intermediate shard and 64×64 scales. With the combined profile, start the prefill worker and proxy as above and start D with the following command.

```bash
DECODE_TUNED_CONFIG_DIR="$PWD/decode-tuned" bash launch.sh decode
```

To repeat the single-GPU decode screening in the FP8 image, mount `../flash-pd/tune-fp8-moe.py`. Run it separately with `--model deepseek-tp4-target` and `--model deepseek-tp4-dspark`, passing `--decode --min-speedup 1.05 --out /out` and a fresh output mount for each run. [Matched serving result](../../reports/vllm-mi300x-decode-moe.md)

`tuning/check_quick_reduce.py` additionally exercises a four-rank collective with 2, 80 and 240 MiB BF16 inputs via `torchrun --standalone --nproc-per-node=4`. Run it in the compatibility image with four idle MI300X GPUs, host IPC and the `tuning/` directory mounted. `test_convert_mxfp4.py` accepts the local checkpoint directory and the path to SGLang’s reference FP8 source containing `cast_e2m1fn_to_e4m3fn`. It compares the CPU conversion using PyTorch and safetensors.

## Source and license

The included SSE proxy is a modified copy of the vLLM v0.34.0 disaggregated serving example. It reads UTF-8 SSE lines on LF/CRLF boundaries, so valid Unicode NEL, line separator and paragraph separator characters inside JSON strings survive network fragmentation. The change applies to both streaming and non-streaming forwarding. The upstream SHA-256 is `d6c1459bd706e9d68c7bd36e53e3b5b11345413db31c8b4d2d5c27532d469c34`. The proxy with overflow routing in this package has SHA-256 `866b3b9d09f160570e078496fd2b290c5821d35105dd167c845e6de4fdbc1087`. The vLLM copyright and Apache-2.0 license accompany the example. The installers verify the original vLLM or AITER source fingerprints before applying local changes. [Official vLLM proxy](https://github.com/vllm-project/vllm/blob/v0.34.0/examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py) · [License](LICENSE-vLLM)
