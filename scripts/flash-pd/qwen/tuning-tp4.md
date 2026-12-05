# Qwen 4P4D 的 TP4 FP8 MoE 调优

Qwen3.8-Flash-Next-FP8 的 4P4D 由一个 TP4 P 和一个 TP4 D 组成。两端的路由专家参数均为每秩 512 个专家、隐藏维 2,560、专家中间维分片 160、top-10 和 FP8 量化块 32×32。P 与 D 分别使用各自的调优表。现有 TP2 表按分片 320、量化块 64×64 查找。

## 已实测的 P 表

`combined` 预填充档配套的表覆盖 8,000、16,000、24,000 行。固定 ROCm 镜像上的配对算子加速分别为 1.301、1.282、1.371 倍。微测计时包括路由对齐和两次专家 GEMM，使用合成预量化输入。旧的 4P4D 组合档使用此 P 表，在 200 条 50K 输入、5K 输出、并发 64 的压测中完成全部请求，整批输出 1,596.66 tok/s。

归档位于 `/data/nvme0/weights/scripts/2026/12/03/flash-pd-transfer/results/qwen-pd/moe-tune-aligned/`，微测见 `qwen-timing.json`，表的 SHA-256 为 `e20a6e4d83e15709804180013e25dc6c4b941ca474a72e35d76020fb1b788856`。[仓库中的 P 表](../tables/qwen-tp4-prefill/)

## 已实测的 TP4 D 表

MTP3 在 64 条解码请求下，目标验证和首个草稿步最多各产生 256 个 token 行，后续草稿步最多 64 行。D 的扫描覆盖少量在途请求、高并发及默认参数在 16/17、64/65 处的切换。

```text
1 4 8 12 16 17 24 32 40 48 56 64 65 80 96 112
128 144 160 176 192 208 224 240 248 256
```

实测使用固定 ROCm 镜像，在单张 MI300X 上检查数值并进行图回放配对计时。门槛为 1.03 倍，26 个形状中 25 个通过，入选形状的加速为 1.067–1.575 倍。`M=1` 保留默认配置。表包含实测行数及用于选择配置的相邻索引，SHA-256 为 `1787c7d4ec4925fdbcd3677878fcb72443a399049ddc27fe85aa45039af87ddb`。64 和 32 用户 KCoder 实测的 D 均加载该表。[D 表](../tables/qwen-tp4-decode-mtp3/) · [图回放原始计时](../../../reports/kcoder-4p4d-20261205/qwen-tp4-decode-timing.json) · [长程实测](../../../reports/qwen3.8-flash-next-fp8-kcoder-4p4d-20261205.md)

## 复现

可以在 CPU 上核对模型形状和预期文件名。TP4 P 默认扫描历史的 8,000、16,000、24,000 行，日后需要复测实测出现的其他行数时可用 `--rows` 指定。

```bash
tuner=scripts/flash-pd/tune-fp8-moe.py
python3 "$tuner" --model qwen-tp4 --describe
python3 "$tuner" --model qwen-tp4 --decode --describe
```

在固定 vLLM ROCm 镜像里用空闲 MI300X 调优。下面的 `TUNE_ROCR_GPU` 使用 ROCr 序号。P 与 D 生成相同文件名，因此使用独立输出目录。

```bash
image=sha256:9c723ee8076c2e9a523f0f2eba334798261e3b7c0f34d4b02009d77918891b49
results=$(mktemp -d)
docker run --rm --pull never --device /dev/kfd --device /dev/dri --group-add video \
  -e ROCR_VISIBLE_DEVICES="$TUNE_ROCR_GPU" \
  -v "$PWD/scripts/flash-pd/tune-fp8-moe.py:/bench/tune.py:ro" \
  -v "$results:/out" --entrypoint python3 "$image" /bench/tune.py \
  --model qwen-tp4 --decode --min-speedup 1.03 --out /out/decode
```

复测 P 时去掉 `--decode`，将输出改为 `/out/prefill`。4P4D 的 `combined` 可用 `QWEN_P4D4_P_MOE_CONFIG_DIR` 指定 P 表。D 可通过 `QWEN_P4D4_D_MOE_CONFIG_DIR` 使用仓库归档表或复测产出。启动前可用下面的命令检查原生 262,144 上下文、实测的 0.95 显存利用率和代理溢出配置。

```bash
launcher=scripts/flash-pd/qwen/launch.sh
export QWEN_P4D4_GPU_MEMORY_UTILIZATION=0.95
bash "$launcher" --p4d4 --kcoder-250k --dry-run prefill combined
QWEN_P4D4_D_MOE_CONFIG_DIR="$PWD/scripts/flash-pd/tables/qwen-tp4-decode-mtp3" \
  bash "$launcher" --p4d4 --kcoder-250k --dry-run decode
bash "$launcher" --p4d4 --kcoder-250k --decode-overflow --dry-run proxy
```

代理的默认溢出策略为 D 连续两个采样达到 60 条运行请求或 KV 占用达到 90% 时，允许 P 最多承接 8 条本地解码。P 的常规预填充队列和 KV 余量仍参与准入判断。将默认策略复制到独立目录，启动代理时设置 `QWEN_P4D4_OVERFLOW_POLICY_DIR`，运行中原子替换该目录的 `config.json` 即可热更新。代理的 `/health` 返回当前策略和修订号。[默认策略](p4d4-policy/config.json)

P、D 的 HTTP 端口为 32451、32452，代理端口为 32453。两端使用 GPU NIXL/UCX 传输。最新 KCoder 轮次关闭 CPU KV 卸载，通过 `--shared-ple` 启用一份主机 PLE，代理分别使用归档的 [64 用户策略](../kcoder-policy/c64/config.json) 和 [32 用户策略](../kcoder-policy/c32/config.json)。
