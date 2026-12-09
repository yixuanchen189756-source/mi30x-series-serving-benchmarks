# AMD Instinct MI30X 系列大模型推理服务基准

本仓库按 GPU 型号记录推理优化和实测结果，覆盖单机 8×MI300X 与 8×MI308X，包含固定请求基准和 KCoder 多轮实测。

## GLM 系列部署配置与镜像

完整版 GLM-5.3 在 MI300X 的固定负载最快组合为 vLLM TP8、FP8 KV、分片索引器与 Native HIP INT4。GLM-5.3-Flash 的冷随机吞吐由双 TP4 共置取得，KCoder 长程实测的最快配置使用 4P4D。[最佳配置、镜像摘要及逐容器参数](reports/glm-serving-profiles/README.md)

## DeepSeek 与 GLM Flash 的八卡最优实测

2026 年 12 月 7 日汇总。每个平台、模型和负载各选一轮完整验收且整轮输出最高的结果。下表按 MI300X／MI308X 顺序列出整机输出，单位为 tok/s。

| 模型 | KCoder 32 会话至 256K | KCoder 64 会话至 128 Ki | 冷随机 50K／5K，C64 |
|---|---:|---:|---:|
| DeepSeek V4.1 Flash | 1,691.26 / 1,309.09 | 1,971.52 / 1,365.79 | 2,644.56 / 1,877.68 |
| GLM-5.3-Flash | 1,310.87 / 1,212.41 | 1,837.29 / 1,488.93 | 1,815.62 / 1,119.20 |

图表同时收录首条成功达到 64 Ki 时的吞吐与用户体验，以及 InferenceX 和 Artificial Analysis 在 MI300X 上的基线。冷随机四组共用同一批输入，均通过 200/200 验收，无本地前缀命中。[完整对比图](flash-external-benchmark-comparison-mi300x-mi308x.png) · [报告、口径与机器可读数据](reports/flash-mi30x-20261207/README.md)

此前的配置对照、延迟与验收记录见 [MI300X／MI308X 八卡压测报告](reports/mi30x-optimal-serving.md)。

## MI300X 的 Qwen 四路 TP2 与共享 PLE

8×MI300X 运行四个独立 TP2 副本。每个副本完成本会话的 Prefill 和 Decode，网关按会话做一致性哈希。四路共用一份 51.20 GB 的 CPU Engram（PLE）权重表，每路有 5,731,743 token 的独立 GPU KV 容量。四个副本直连与网关均通过 50K 冷暖检索，两轮正式测量均无 KV 抢占。

| KCoder 用户 | 首个达标输入 | 成功请求 | 整轮输出 tok/s | 60 秒峰值 tok/s | 首 token P50 | 单用户持续解码 P50 |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 131,164 token | 1,727 | **1,986.42** | 3,389.97 | 1.68 秒 | 65.96 tok/s |
| 32 | 257,003 token | 3,597 | **2,137.05** | 2,746.54 | 1.28 秒 | 94.14 tok/s |

整轮输出相比 MI300X 原 4P4D 提高 **6.08%** 和 **27.41%**，达到 MI308X 四路 TP2 的 **87.98%** 和 **94.74%**。MI300X 本轮用 Triton FP8 MoE 和 KCoder 2.0.63 CLI，MI308X 对照用 AITER FP8 MoE、GPU Engram、INT4 QuickReduce 和 KCoder app-server。[完整数据与验收](reports/kcoder-qwen-mi300x-four-tp2-20261206/README.md) · [启动与验证](scripts/flash-pd/qwen/four-tp2/README.md)

在同一对 MI300X GPU 上，启用 INT4 QuickReduce 后，50K/512 固定负载复测从 **84.39 提高至 89.62 输出 tok/s（+6.20%）**，P95 首 token 从 **88.85 降至 83.80 秒**。四路启动器提供对应的 `triton-int4` 配置，80 用户长程基线沿用原 Triton 配置。[INT4 参数和验收](scripts/flash-pd/qwen/four-tp2/README.md#int4-quickreduce)

## 完整版 GLM-5.3 的 MI300X TP8 实测

### KCoder 长程用户体验

在单机 8×MI300X 上用 KCoder 2.0.63 执行多轮任务，持续增长会话上下文。1、2、4、8 用户轮的统计截止于首条成功达到 131,072 输入 token 的请求。16 用户轮截到首条成功达到 100,000 输入 token 的请求，实际输入为 **103,919 token**。

每个用户数选取单用户解码 P50 最高的一轮，首 token 延迟取自同一轮。两项体验指标均先取每位用户的整轮中位数，再对用户取 P50。整轮 PP 计入缓存输入。

![GLM-5.3 在 8×MI300X 上的 KCoder 实测，按 1、2、4、8、16 用户列出最佳单用户解码 P50 及同轮的首 token 延迟和吞吐](glm53-mi300x-kcoder-tpm-pp-tg-ttft.png)

### 4 用户 CPU KV 卸载对照

三组在 8×MI300X 上以 vLLM TP8 运行相同的 KCoder 任务，统一统计到首个成功达到 131,072 输入 token 的请求。原始基线有 1,046,464 token 的 GPU KV，使用 Rust 前端和默认的 AITER 通信设置。两个限容组均用 Python 前端和相同的通信设置，GPU KV 固定为 300,032 token。卸载组的 192 GiB 主存可容纳 532,288 token 的 KV。

![GLM-5.3 KCoder 四用户三组 KV 配置的吞吐、首 token 延迟和单用户解码速度对比](glm53-mi300x-kcoder-kv-offload-comparison.png)

同为 30 万 GPU KV，开启卸载后整轮输出从 **159.85 提升到 234.21 tok/s（+46.5%）**，单用户解码 P50 从 **74.03 提升到 89.43 tok/s**，首 token P50 从 **1.34 增至 2.72 秒**。原始充足 KV 基线的整轮输出为 **237.85 tok/s**，首 token P50 为 **0.95 秒**。

两个限容组继续跑到首条成功请求达到 144,000 输入 token 时，100,000–131,072 输入 token 区间的首 token P50 从 **80.2 降至 16.0 秒**。卸载组累计从主存回载 **1.78 TB** KV，按各 TP rank 的 DMA 字节数及累计拷贝耗时计算，加权平均 **53.0 GB/s**。

### Mooncake SSD KV 回载

在 8×MI300X 上使用 vLLM TP8 和 Mooncake ROCm 0.3.14。独立 Store 通过本机 TCP 连接，GPU KV 固定为 **100,032 token**，Store 的主存 KV 池为 **2 GiB**，本地 NVMe SSD 配额为 **64 GiB**。SSD 回载暂存区为 **4 GiB**。

| 场景 | SSD 回载量 | 回载速度 | 验证结果 |
|---|---:|---:|---|
| 单 GPU，重复回载三次 | 185.9 MB／次 | **0.85 GB/s** | 三次均完整回载，数据校验一致 |
| TP8，单条 4,096-token 请求 | 1.56 GB（8 个 rank 合计） | **0.70 GB/s** | 8 个 rank 均成功，复用 4,032 个输入 token |

TP8 整个回载窗口耗时 **2.22 秒**，NVMe 实际读取 **1.56 GB**。同一条验证码召回请求的首 token 延迟，GPU 热命中、冷算和 SSD 回载分别为 **0.28、0.43 和 2.49 秒**，三种路径均答对。

4 用户 KCoder 续跑时，多个长前缀同时回载触发暂存区 `BUFFER_OVERFLOW`，这组配置没有可报告的稳定整轮输出吞吐。[机器可读实测记录](reports/glm53-mooncake-ssd-20261208.json)

### 固定请求吞吐

**8×MI300X、vLLM 0.34.0、单实例 TP8 共置。** 在 128 条、8,192 输入／1,024 输出、并发 128 的负载下，预填充分片索引器加 Native HIP INT4 大消息归约达到 **1,095.52 输出 tok/s**，比同版本 16K 批预算对照提高 **14.53%**。128 路稳定解码窗口达到 **2,383.19 输出 tok/s**，每路平均 **18.62 tok/s**。

| TP8 配置 | 整批输出 tok/s | 首 token P50 | TPOT P50 |
|---|---:|---:|---:|
| 16K 批预算对照 | 956.55 | 42.60 秒 | 91.13 ms |
| **16K、分片索引器、Native HIP INT4 大消息归约** | **1,095.52** | **33.28 秒** | **83.26 ms** |
| 最优组合加八头 MLA 和解码 BF16 归约 | 1,026.81 | 36.43 秒 | 88.00 ms |

各组均完成 128/128 条，最快组合通过 8,192、8,197 和 50,000 token 的冷召回。最优整批吞吐达到 AMD 公开参考的 **71.51%**。[完整报告](reports/glm53-tp8-20261206/README.md) · [复测脚本](scripts/glm53-tp8/README.md) · [指标摘要](reports/glm53-tp8-20261206/benchmark-evidence.json)

## DeepSeek-V4.1-Flash-1017 在 MI300X 上的解码端 MoE 对照

**8×MI300X、vLLM 0.34.0、4P4D。只替换解码端主模型和 DSpark 草稿的 FP8 MoE 参数表，整批输出从 2,371.58 提至 2,564.73 tok/s（+8.14%）。** 两组均通过同一批 200 条、50,000 输入／5,000 输出、并发 64 的请求验收，各输出 100 万 token。

| 指标 | 原组合配置 | D 端 MoE 调优 |
|---|---:|---:|
| 整批耗时 | 421.66 秒 | **389.90 秒** |
| P95 首 token 延迟 | 77.42 秒 | **76.55 秒** |
| 平均输出 token 间隔 | 19.68 ms | **18.62 ms** |
| 累计输出 20%–80% 区间吞吐 | 2,896.76 tok/s | **3,031.45 tok/s** |

两轮本地缓存命中量和 NIXL 传输量相同。主模型和草稿的参数分别按 MI300X 上的实际专家形状筛选。[完整结果、正确性检查与复现](reports/vllm-mi300x-decode-moe.md)

## MI300X 三模型的 4P4D KCoder 对照

DeepSeek、GLM-5.3-Flash 和 Qwen 均使用 8×MI300X、4P4D、双端 `0.95` 显存利用率及 262,144-token 引擎上下文。64 用户轮使用 D48/P16，首条成功达到 131,072 输入 token 时停测。32 用户轮使用 D24/P8，首条成功达到 256,000 输入 token 时停测。六轮的 P、D 均无 KV 抢占。[六轮综合表](reports/vllm-mi300x-kcoder-4p4d-summary-20261205.md) · [64 用户策略](scripts/flash-pd/kcoder-policy/c64/config.json) · [32 用户策略](scripts/flash-pd/kcoder-policy/c32/config.json)

| 模型 | 64 用户整轮输出 | 32 用户整轮输出 | 32 用户单用户解码 P50 |
|---|---:|---:|---:|
| DeepSeek-V4.1-Flash-1017 | 1,940.24 tok/s | 1,517.69 tok/s | 57.74 tok/s |
| GLM-5.3-Flash | 1,837.29 tok/s | 1,310.87 tok/s | 50.18 tok/s |
| Qwen3.8-Flash-Next-FP8 | 1,872.52 tok/s | 1,677.34 tok/s | 73.59 tok/s |

用户体验按停测前 60 秒完成请求的用户等权统计。各报告记录启动参数、P/D 容量、正确性验收、上下文达标请求及当时的解码负载。[DeepSeek 共享 Engram](reports/vllm-mi300x-deepseek-kcoder-shared-engram-20261205.md) · [GLM 原生 GPU KV](reports/glm-5.3-flash-kcoder-4p4d-aligned-20261205.md) · [Qwen 共享 PLE](reports/qwen3.8-flash-next-fp8-kcoder-4p4d-20261205.md) · [机器可读汇总与验收](reports/kcoder-4p4d-20261205/)

另有 Qwen 2P6D、6P2D 和早期 4P4D 筛选，以及 GLM 2P6D 的 TP2 算子计时。[拓扑筛选记录](reports/kcoder-layout-screening-20261205/README.md)

## MI308X 三模型的 KCoder 长程实测

8×MI308X，KCoder 2.0.63。DeepSeek 使用双 TP4/EP4 共置，GLM Flash 使用 4P4D，Qwen 使用四路独立 TP2。64 用户轮首个成功请求达到 131,072 输入 token 时停测。32 用户轮的阈值为 256,000 token，六轮均达标。

DeepSeek 的两个副本各自启用 CPU Engram offload，归档配置没有跨副本共享表挂载。Qwen 的四个副本各自在 GPU 上加载 PLE，`cpu_offload` 为 `false`。[两款模型的启动参数和挂载](reports/kcoder-mi308x-20261206/runtime-config.json)

| 模型 | 64 用户整轮输出 | 32 用户整轮输出 | 32 用户单用户解码 P50 |
|---|---:|---:|---:|
| DeepSeek-V4.1-Flash-1017 | 1,365.79 tok/s | 1,309.09 tok/s | 43.80 tok/s |
| GLM-5.3-Flash | 1,488.93 tok/s | 1,212.41 tok/s | 46.42 tok/s |
| Qwen3.8-Flash-Next-FP8 | 2,257.75 tok/s | 2,255.58 tok/s | 91.30 tok/s |

[六轮完整表、三模型调优细节与逐请求回执](reports/kcoder-mi308x-20261206/README.md) · [压测结果图](reports/kcoder-mi308x-20261206/kcoder-results.png)

## Qwen 与 GLM 的 vLLM 预填充、解码分离实测

每组在单机八卡上重放相同的 200 条请求，每条 50,000 个输入 token、5,000 个输出 token，客户端并发 64。下表按最后一个请求完成时的整批墙钟时间计算输出吞吐。

| 模型与此次改动 | 对照输出 tok/s | 改动后输出 tok/s | 整批变化 |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next-FP8，6P2D、TP2、MTP3，扩展 D 端 FP8 MoE 参数表 | 2,478.93 | **2,485.21** | +0.25% |
| GLM-5.3-Flash，4P4D、TP4、MTP5，P 端启用 INT4 QuickReduce | 1,514.11 | **1,645.46** | **+8.67%** |
| GLM 在 P 端 INT4 基础上补充六个密集 FP8 GEMM 形状 | 1,645.46 | 1,615.42 | −1.83% |

GLM 的 P 端 INT4 组在这批 4P4D 参数对照中的整轮输出最高。密集 GEMM 调优令 P 提前 13.48 秒交付完 200 条，D 的排空阶段多用约 25 秒。Qwen 扩展表与上一版整批吞吐基本持平，P99 输出间隔从 32.98 增至 40.55 ms。[完整结果、延迟分布与测量方法](reports/flash-pd-20261204/README.md) · [Qwen 启动器](scripts/flash-pd/qwen/launch.sh) · [GLM 启动器](scripts/flash-pd/glm/launch.sh)

## GLM-5.3-Flash 的早期 KCoder 长程会话

**32 用户，8×MI300X、4P4D。** P 使用 RCCL 和每卡 84 GiB GPU KV，P、D 两端各配置 64 GiB lazy CPU KV。D 的解码溢出触发阈值为 28 条运行请求。半数用户达到 200 Ki 时，首 token P50 为 **2.01 秒**，单用户解码 P50 为 **45.28 tok/s**。报告截止于首条成功越过 256 Ki 的请求，实际输入 **262,434 token**。[32 用户实测报告](reports/glm-5.3-flash-kcoder-c32-20261205.md)

64 用户实测覆盖纯 PD、P 承接溢出解码和双端 lazy CPU KV 三组配置。[64 用户实测报告](reports/glm-5.3-flash-kcoder-c64-20261205.md) · [C64 启动与调度配置](scripts/flash-pd/glm/kcoder-c64/README.md)

## DeepSeek vLLM 4P4D 的早期组合优化

两组均使用单机 8 张 AMD Instinct MI300X（gfx942），预填充和解码各自 TP4，主模型和五 token 的 DSpark 草稿模型都使用 W8A8 Triton 路由专家。组合组把预填充每步总预算从 16,384 提至 24,576，保留单请求 8,192 阈值，同时启用 SWA bounded replay、调整预填充索引打分内核、调优主模型 MoE 并使用 INT4 QuickReduce。

| 指标 | 8,192 阈值对照 | 组合优化 |
|---|---:|---:|
| 整批输出吞吐 | 1,478.02 token/s | **2,371.58 token/s** |
| 平均首 token 延迟 | 133.55 秒 | **19.96 秒** |
| P95 首 token 延迟 | 170.63 秒 | **77.42 秒** |
| 首 token 后的平均输出间隔 | **10.59 ms** | 19.68 ms |

组合组的整批输出吞吐提高 60.46%，同时单条请求的平均输出间隔变长。组合组另通过 50,000-token 冷、暖检索和峰值并发 16 的 20/20 条聊天任务。[测试方法与验收结果](reports/vllm-mi300x-pd.md) · [vLLM 优化策略 HTML](reports/vllm-mi300x-optimizations.html) · [启动、压测与验收脚本](scripts/vllm-gfx942/README.md)

## SGLang：八卡共置与 4P4D

SGLang 实验比较同一台机器上的两种部署。TP8 共置组用全部八卡同时承担预填充和解码，4P4D 组拆分这两个阶段。两组均在加载时将主模型和 DSpark 的路由专家从 FP4 转成块量化 FP8，使用 Triton MoE、FP8 KV 与 FP8 预填充索引打分。SGLang 原生客户端通过流式 `/generate` 提交种子 42 的固定随机 token ID，正式负载同为 C64、200 条、每条 50,000 入 / 5,000 出。两组各在计时前预热一条，200/200 均完成，逐请求输入与缓存命中一致。

| SGLang 指标 | TP8 共置 | 4P4D |
|---|---:|---:|
| 整批输出吞吐 | 703.11 token/s | **1,269.76 token/s** |
| 最高连续 60 秒解码速率 | **2,219.79 token/s** | 1,563.97 token/s |

4P4D 的整批输出吞吐比 TP8 共置高 **80.6%**。TP8 共置在连续 60 秒的峰值窗口里解码更快。vLLM 使用经 NIXL 代理的流式 completions 客户端；两节报告分别列出各自的计时、缓存和验收证据。[SGLang 完整报告](reports/benchmark.md) · [两组结果 JSON](reports/comparison.json) · [服务端复现](scripts/SERVING.md) · [客户端与采样](scripts/BENCHMARK.md) · [索引打分验证](indexer/README.md)

## MI308X 上的 DeepSeek-V4.1-Flash-1017

同一台八卡 MI308X 服务器使用 vLLM，重放与 MI300X vLLM 参考逐条一致的 200 条输入。每条 50,000 输入 / 5,000 输出，客户端并发 64，各组均完成 200/200。吞吐按整批已验收输出 token 除以正式批次用时计算。

| MI308X 配置 | 整批用时（秒） | 整批输出 tok/s | 平均首 token（秒） |
|---|---:|---:|---:|
| 4P4D 基线 | 1,663.92 | 600.99 | 222.89 |
| 4P4D 优化 | 636.79 | 1,570.37 | 54.94 |
| 双 TP4/EP4 共置，小批 MoE 优化与 Prefill 间隔 16 | 530.63 | **1,884.54** | 19.75 |

优化 4P4D 通过 50K 冷、暖检索，双 TP4 的两个实例也分别通过。报告列出 NUMA 停顿排查、两种部署的算子和调度配置，以及逐请求验收收据。[实测报告与收据](reports/vllm-mi308x-deepseek.md) · [结果 JSON](reports/vllm-mi308x-deepseek.json)
