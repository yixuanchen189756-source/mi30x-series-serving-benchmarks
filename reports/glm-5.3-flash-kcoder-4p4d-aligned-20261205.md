# GLM-5.3-Flash 在 8×MI300X 上的 4P4D KCoder 长程压测

2026 年 12 月 5 日，两轮 KCoder 从新会话开始，以多轮研究和工具调用积累上下文。**64 用户**轮在首个 128 Ki 输入完成时停测，累计输出 **1,837.29 tok/s**，P+D 的 60 秒输出峰值为 **2,318.17 tok/s**。**32 用户**轮在首个 256,000 token 输入完成时停测，累计输出 **1,310.87 tok/s**，60 秒峰值为 **1,556.84 tok/s**。两轮共用同一组服务，采样窗口内 P、D 的 KV 抢占增量均为零。

## 服务配置和 GPU KV

- 单机 8×AMD Instinct MI300X（gfx942），vLLM 0.34.0 ROCm。P 使用 GPU 0–3，D 使用 GPU 4–7，各为 TP4，启用 MTP5、GPU 前缀缓存和 NIXL/UCX KV 交接。两端显存利用率均为 0.95，各有 96 个请求槽位，上下文上限为 262,144 token。vLLM 按显存测量分配 GPU KV，CPU KV 卸载关闭。
- P 的每步预算为 24,576 token，单条长预填充阈值为 8,192。P 使用 RCCL、`mfma_r4_w4` 索引器变体和 TP4 FP8 MoE 预填充表。D 的每步预算为 8,192 token，使用自定义 all-reduce 和 TP4 MTP5 FP8 MoE 解码表。服务启用图像输入，禁用视频输入，本轮客户端走文本与工具调用。[启动器](../scripts/flash-pd/glm/launch.sh) · [P 调优表](../scripts/flash-pd/tables/glm-prefill/) · [D 调优表](../scripts/flash-pd/tables/glm-decode-mtp5/)

| 引擎 | TP0 报告的每卡可用 KV 显存 | GPU KV 容量（token） | 按 262,144 token 折算并发 |
|---|---:|---:|---:|
| P | 91.59 GiB | 7,046,430 | 26.88 |
| D | 97.59 GiB | 7,507,804 | 28.64 |

两端的 GPU KV 池分别分配，容量合计为 14,554,234 token。启动阶段两端曾报告共享内存广播等待超过 60 秒，JIT 预热和初始化随后完成。正式计时在 API 就绪、边界与长输入召回验证通过后开始。

### P/D 交接验证

2,306 和 2,320 token 的边界探针均正确召回答案，D 通过 NIXL 分别接收 2,305 和 2,319 个外部输入 token，各在本地计算最后一个输入 token。50,000 token 的冷请求也通过，D 接收 **49,999 个外部 KV token** 和 **2,728,075,264 字节**，记录四次 NIXL 传输，传输失败、通知失败及过期均为零。D 的四个 TP 进程均记录了 `rocm_ipc/rocm_ipc` 的 UCX zero-copy 数据通道。[验证数据](kcoder-4p4d-20261205/glm-recall.json)

## 端到端输出吞吐

从该轮客户端开始计时，到首条成功达到输入阈值的请求完成。累计输出以成功流式收据的 `completion_tokens` 总和除以墙钟用时。60 秒峰值以 P、D 的引擎生成计数器之和计算，包含窗口内在途请求已生成的 token 和 PD 交接时 P 侧引擎生成的 token。

| 轮次 | UTC 计时窗口 | 用时（秒） | 成功 / 流式收据 | PD / P 本地 | 输入 token | 输出 token | 累计 tok/s | 60 秒峰值 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C64 · 128 Ki | 09:20:40.915–09:40:34.763 | 1,193.85 | 2,165 / 2,165 | 1,858 / 307 | 132,862,702 | 2,193,446 | **1,837.29** | **2,318.17** |
| C32 · 256,000 | 09:40:37.306–10:24:17.511 | 2,620.20 | 2,893 / 2,893 | 2,312 / 581 | 377,602,979 | 3,434,753 | **1,310.87** | **1,556.84** |

峰值窗口分别为 09:24:44.143–09:25:44.143 和 09:43:30.207–09:44:30.207 UTC。KCoder 的轮次日志另有 14 次和 58 次尝试未被任务执行器判为已验收，计数包含重试。两轮停在首条达标流式请求，任务计划仍有后续轮次。

## 用户体验和引擎负载

最后 60 秒内，每位用户取最近一次有完整计时的成功请求，再按用户等权计算。单用户解码速度按 `(输出 token 数 − 1) / (请求用时 − 首 token 延迟)` 计算。

| 轮次 | 用户样本 | 输入 token P50 | 首 token 均值 / P50（秒） | 单用户解码均值 / P50（tok/s） |
|---|---:|---:|---:|---:|
| C64 · 128 Ki | 45 | 100,679 | 1.69 / **1.56** | 36.72 / **35.04** |
| C32 · 256,000 | 25 | 236,655 | 1.97 / **1.96** | 54.45 / **50.18** |

| 首个达标请求 | 路由 | 输入 token | 已缓存输入 token | 输出 token | 首 token（秒） | 单请求解码（tok/s） |
|---|---|---:|---:|---:|---:|---:|
| C64 · `session-21` | PD | **131,404** | 130,176 | 939 | 3.37 | 28.78 |
| C32 · `session-30` | PD | **256,816** | 251,136 | 159 | 2.30 | 86.24 |

负载快照取各时刻之前最近一次采样。P 本地在途数来自代理，D 运行数来自引擎调度器。D 全轮采样运行数峰值分别为 57 和 32。

| 轮次 | P 本地在途 发出 / 完成 | D 运行 发出 / 完成 / 完成前 60 秒均值 | P KV 发出 / 完成 | D KV 发出 / 完成 | 全轮 KV 峰值 P / D | KV 抢占 P / D |
|---|---:|---:|---:|---:|---:|---:|
| C64 · 128 Ki | 15 / 10 | 47 / 54 / 48.16 | 22.64% / 14.48% | 63.93% / 74.14% | 25.61% / 74.14% | 0 / 0 |
| C32 · 256,000 | 4 / 4 | 22 / 21 / 22.21 | 19.01% / 19.51% | 66.91% / 60.71% | 30.64% / 76.42% | 0 / 0 |

两轮使用不同的用户并发、任务清单和停测阶段。单条达标请求和最后 60 秒的用户分布均记录在表中，解读吞吐和延迟时以对应的样本窗口为准。原始聚合与负载数据见 [C64](kcoder-4p4d-20261205/glm-c64.json) 和 [C32](kcoder-4p4d-20261205/glm-c32.json)。

## 复现

从仓库根目录使用同一份外部策略目录。C64 采用 D48/P16、P 每个准入槽预留 0.03 的 KV 比例，C32 使用 D24/P8、预留 0.05。两轮 D 等待阈值为 0，D KV 比例高低线为 0.90 和 0.85，P KV 准入上限为 0.65。启动后通过代理 `/health` 核对当前策略。C32 实测通过同一代理热切换至修订号 2。[C64 策略](../scripts/flash-pd/kcoder-policy/c64/config.json) · [C32 策略](../scripts/flash-pd/kcoder-policy/c32/config.json)

```bash
export GLM_MODEL_DIR=/data/nvme0/weights/GLM-5.3-Flash
export GLM_CACHE_ROOT=/data/nvme0/weights/.runtime-cache
export GLM_PD_OVERFLOW_POLICY_DIR="$(mktemp -d)"
cp scripts/flash-pd/kcoder-policy/c64/config.json "$GLM_PD_OVERFLOW_POLICY_DIR/config.json"

launcher=scripts/flash-pd/glm/launch.sh
bash "$launcher" --kcoder-native prefill
bash "$launcher" --kcoder-native decode
bash "$launcher" --kcoder-native --decode-overflow proxy
curl --noproxy '*' -fsS http://127.0.0.1:32250/health

mkdir -p results
python3 -B scripts/flash-pd/glm/check-transfer.py --mode smoke --lengths 2306 2320 --output results/glm-kv-boundary.json
python3 -B scripts/flash-pd/glm/check-transfer.py --mode recall50k --output results/glm-recall50k.json
```

C64 停测后等待 P、D 清空在途请求。将 `scripts/flash-pd/kcoder-policy/c32/config.json` 复制到策略目录中的 `config.next`，再在同目录执行 `mv -T config.next config.json`，核对 `/health` 后开始 C32。

客户端使用 KCoder `2.0.63-271ba0227-657ac388`。本机实测的任务包在对应控制目录下，C64 计划 1,258 轮，C32 计划 626 轮。通过本机工作区的 `run-kcoder-research.py` 获取流式收据。将 `BENCH_ROOT` 指向下文的原始数据根目录，`KCODER_BIN` 指向该版本的二进制文件。为每轮指定对应的 `WORKLOAD_PACKAGE` 和全新的 `RUN_DIR`，并使用相应控制目录的 `run.py` 逻辑对首条达标请求停测和留存引擎快照。

```bash
python3 -B "$BENCH_ROOT/run-kcoder-research.py" \
    --package "$WORKLOAD_PACKAGE" --out "$RUN_DIR" --port 32250 --meter-port 31990 \
    --prefill-port 32251 --decode-ports 32252 --timeout 900 --context-limit 262144 \
    --output-limit 32768 --output-headroom-tokens 4096 --wire-output-limit 32768 \
    --no-cpu-offload --pd-route-affinity --kcoder-binary "$KCODER_BIN"
```

原始数据的本机根目录为 `/data/nvme0/weights/scripts/2026/12/04/glm-opencode-mi300x/`。C64 控制目录为 `research-kcoder-glm53flash-c64-p4d4-128ki-gpu0950-overflow-d48-control/`，包含 `summary-through-128ki.json`、`first-crossings.json`、`kcoder-plan.json`、启动时的 KV 容量和召回日志。C32 控制目录为 `research-kcoder-glm53flash-c32-p4d4-256k-gpu0950-overflow-d24-control/`，包含 `summary-through-256k.json`、`first-crossings.json`、`kcoder-plan.json` 和 `overflow-switch.json`。对应的输出目录去掉 `-control` 后缀，流式收据在 `model-requests.jsonl`，引擎采样在同名前缀的 `-runtime.jsonl`。
