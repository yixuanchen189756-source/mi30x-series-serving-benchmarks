# GLM-5.3-Flash on eight MI300X with one TP2 prefill and three TP2 decoders

The TP2 MoE microbenchmarks completed. The service test stopped during initialization of the prefill engine and first decode replica. The [topology screening report](../../../../reports/kcoder-layout-screening-20261205/README.md#glm-53-flash-2p6d) records the checked scope and timings.

Each request goes to prefill and then to one decode replica. The proxy selects decoders round-robin per request. Each decoder has its own prefix cache and NIXL connection. A later turn from the same session can land on another decoder. The prefill engine performs the native first-token handoff, and the chosen decoder serves the completion.

| Component | Physical GPU numbers from `rocm-smi` | vLLM `--device-ids` on the preparation host | HTTP port | NIXL side port |
|---|---|---|---|---|
| Prefill | 0,1 | 2,3 | 32451 | 32551 |
| Decode 0 | 2,3 | 1,0 | 32452 | 32561 |
| Decode 1 | 4,5 | 6,7 | 32453 | 32571 |
| Decode 2 | 6,7 | 5,4 | 32454 | 32581 |
| Proxy, one decoder | — | — | 32455 | — |
| Proxy, three decoders | — | — | 32450 | — |

All endpoints bind to loopback. The launcher obtains the local SMI-to-ROCr mapping from KFD topology and prints the resulting device list. The role caches live under `GLM_CACHE_ROOT`. Set `GLM_MODEL_DIR` to the local GLM-5.3-Flash checkpoint. The launcher requires the cached vLLM ROCm 0.34 image with ID `sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7`.

## Inspect a plan

Run these commands in this directory. They only read the local topology, configuration files and proxy source.

```sh
python3 launch.py all --decoders 1 --dry-run
python3 launch.py all --decoders 3 --dry-run
python3 launch.py prefill --shell
```

The default context is 294,912 tokens, with MTP5 and image input enabled and video disabled. Both roles use RCCL for TP collectives, Triton FP8 experts and native GPU-only NIXL. Prefill defaults to 96 scheduler slots, a 24,576-token batch budget and an 8,192-token per-request long-prefill threshold. Each decoder defaults to 32 scheduler slots and an 8,192-token batch budget. Per-role GPU memory utilization defaults to 0.975. Override these with `--p-seqs`, `--d-seqs`, `--p-batch`, `--d-batch`, `--p-threshold`, `--p-fraction` and `--d-fraction`. The runtime profiles a new KV pool after TP2 weight allocation. Check each TP2 engine's startup capacity and actual media/MTP handoff before benchmarking concurrency or long contexts.

## Supply a measured TP2 MoE table

```sh
python3 launch.py all --decoders 3 --p-moe-table-dir "$P_TABLE_DIR" --d-moe-table-dir "$D_TABLE_DIR" --dry-run
```

Each directory must contain `E=288,N=1024,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json`. The launcher validates the rows, reports the SHA-256 and mounts only that file read-only. Omit either option to use the image defaults for that role. All three decoders share the selected decode table. The measured tables are available for [P](../../tables/glm-tp2-prefill/) and [D](../../tables/glm-tp2-decode-mtp5/).

## Bring up in stages

Once these devices are available, use the same model, scheduler and tuning arguments whenever a role is started. Running the one-decoder setup first allows direct checks of text, media, MTP output and repeated-prefix requests before adding two decode replicas.

```sh
python3 launch.py all --decoders 1 --start
python3 launch.py decode1 --start
python3 launch.py decode2 --start
python3 launch.py proxy --decoders 3 --start
```

The one-decoder and three-decoder proxies use independent container names and ports. Starting a proxy waits for the configured workers' `/health` endpoints. A running role with the same configuration is reused. A role name already associated with a different configuration is reported and left for the operator to resolve.

For offline CLI checks, render the two `all` plans to JSON and pass both files to `check-plan.py --plan <one.json> --plan <three.json> --proxy <proxy.py>` inside the pinned image. Use the proxy from `scripts/vllm-gfx942/disagg_proxy_multiturn_sse_lf.py`. This exercises the shipped vLLM parser and the repository proxy parser without GPU access or inference.
