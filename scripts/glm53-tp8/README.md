# GLM‑5.3 TP8 on 8× MI300X

The validated full GLM‑5.3 configuration uses vLLM 0.34.0, a single TP8 service, FP8 KV cache, AITER linear and MoE dispatch, a 16,384-token batch budget, and 128 running requests. The best archived run completed 128 requests and produced 131,072 output tokens at **1,095.5 output tok/s** with 8,192 input and 1,024 output tokens per request.

- **Prefill scorer.** Select the existing AITER Triton FP8 unpaged scorer on gfx942. The TP8 prefill path distributes eligible GLM DSA query rows across ranks and all-gathers request-relative top-k indices. Signed 16-bit packing preserves the `-1` sentinel. The guard retains the original path for decode and unsupported prefill chunks.
- **Communication.** The native HIP QuickReduce shim enables INT4 for eligible TP payloads from 16 through 256 MiB. Smaller messages use the existing dispatch.
- **MoE.** The runner recreates the effective AITER MoE table from the pinned image and checks SHA-256 `4b61ac7d1dc6e1200705f3a47785eaf04fadc4abb8b35cbcf1c3514eeb521607`. This is the exact table mounted in the best run.

## Build and run

Use Linux Docker, ROCm device nodes, eight idle MI300X GPUs, `rocm-smi`, `ss`, `flock`, `jq`, `curl`, and Python 3. Provide a local full GLM‑5.3 checkpoint with its original config, tokenizer, and weight index.

The originally benchmarked image ID was `sha256:58d9b9ee7c06da20c416788be70f924aa9da776e2f5ecf0ae008df9e5c2ee817`. The pinned source image is `vllm/vllm-openai-rocm@sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7`. It must already exist in the local Docker store by that digest or the matching historical image ID. Load the image from your local archive or pull that exact digest where the registry is available.

```bash
bash scripts/glm53-tp8/build-image.sh
bash scripts/glm53-tp8/bench.sh --plan
bash scripts/glm53-tp8/bench.sh /path/to/GLM-5.3 /path/to/results
```

The offline builder recreates the original Triton prefill adjustment, native HIP QuickReduce, and TP-sharded indexer from the pinned base. It checks the three resulting vLLM source files against the benchmarked image byte for byte. The archived Triton prefill and native HIP intermediate image IDs were `sha256:73a952e9131fa1fbdaa8a1b17b6726bcc17d11d86c1deb16554f663cccf51597` and `sha256:945891b7369c57cb5cf1952e48799336fc040b5d52ea826383d6876b6a7a85c0`, respectively. Docker layer creation yields a new image ID for the reconstruction. The runner prefers the original image when loaded, then uses `glm53-tp8:0.34.0-repro`. Set `GLM53_TP8_IMAGE` to choose an equivalent image by ID.

The runner uses loopback port 33051 by default. Set `GLM53_BENCH_PORT` to use another free port. It checks exact 8,192-, 8,197- and 50,000-token semantic recalls before the timed run, verifies sharded dispatch at both short lengths, and checks that all 128 timed requests met the token budget. The result folder contains `result.json`, `comparison.json`, the launch provenance, recall receipts, and metrics. The runner stops and removes its benchmark container after preserving the logs.

QuickReduce source derives from vLLM. [vLLM Apache-2.0 license](../vllm-gfx942/LICENSE-vLLM)
