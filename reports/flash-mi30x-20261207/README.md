# MI300X 与 MI308X 的 Flash 推理对比

截至 2026 年 12 月 7 日，按每个平台、模型和负载的最高整轮输出吞吐选取完整实测。DeepSeek 使用 V4.1 Flash 1017，GLM 使用 GLM-5.3-Flash。两台自测平台各用八张卡。图中同时列出 MI300X 的公开结果及实际用卡数。[完整对比图](../../flash-external-benchmark-comparison-mi300x-mi308x.png) · [机器可读数据](benchmark-evidence.json)

## KCoder 长程会话

KCoder 从新会话开始执行多轮任务。32 会话轮截止于首个成功完成且输入至少为 256,000 token 的请求，64 会话轮的阈值为 131,072 token。整轮吞吐计入截止前完整成功回执的输出。用户体验在末窗 60 秒内按每位用户最近一条完整请求取 P50。

| 模型 | 会话 | GPU | 整轮输出 tok/s | 首 token P50 | 单用户解码 P50 |
|---|---:|---|---:|---:|---:|
| DeepSeek | 32 | 8×MI300X | 1,691.26 | 1.76 s | 63.88 tok/s |
| DeepSeek | 32 | 8×MI308X | 1,309.09 | 1.89 s | 43.80 tok/s |
| DeepSeek | 64 | 8×MI300X | 1,971.52 | 0.95 s | 40.53 tok/s |
| DeepSeek | 64 | 8×MI308X | 1,365.79 | 1.91 s | 27.55 tok/s |
| GLM Flash | 32 | 8×MI300X | 1,310.87 | 1.96 s | 50.18 tok/s |
| GLM Flash | 32 | 8×MI308X | 1,212.41 | 2.24 s | 46.42 tok/s |
| GLM Flash | 64 | 8×MI300X | 1,837.29 | 1.56 s | 35.04 tok/s |
| GLM Flash | 64 | 8×MI308X | 1,488.93 | 1.76 s | 30.27 tok/s |

## 首个成功达到 64 Ki

从上述同一批长程实测截取早期窗口，截止于首个输入至少为 65,536 token 的完整成功请求，计入该回执。根据截止时刻重新计算最近 60 秒的用户体验。下表中两个数值按 MI300X／MI308X 排列。

| 模型 | 会话 | 达标耗时（秒） | 截至达标输出 tok/s | 首 token P50（秒） | 单用户解码 P50（tok/s） |
|---|---:|---:|---:|---:|---:|
| DeepSeek | 32 | 42.38 / 85.16 | 1,227.39 / 850.66 | 1.04 / 1.75 | 61.64 / 43.18 |
| DeepSeek | 64 | 94.08 / 74.34 | 1,634.92 / 897.28 | 1.05 / 2.88 | 36.22 / 21.15 |
| GLM Flash | 32 | 135.97 / 121.95 | 654.44 / 383.02 | 1.52 / 13.00 | 45.00 / 75.62 |
| GLM Flash | 64 | 172.48 / 171.99 | 787.60 / 397.14 | 6.76 / 37.30 | 33.02 / 79.35 |

机器可读数据另列全轮中输入不超过 65,536 token 的逐请求中位数，样本权重与上表的末窗用户等权口径不同。[前 64 Ki 与请求筛选结果](benchmark-evidence.json) · [MI308X 逐请求回执](../kcoder-mi308x-20261206/README.md#计时与原始证据)

## 冷随机 API 压测

每轮直接发出 200 条独立随机 token ID 请求，每条恰好 50,000 输入和 5,000 输出，客户端峰值并发 64。两台机器重放同一输入清单。预热使用独立输入，正式测量各通过 200/200、10,000,000 输入与 1,000,000 输出 token 验收，本地前缀命中为零。MI300X 的 GPU0 与已有服务共用，MI308X 测试独占 GPU。吞吐按整批墙钟计算。

| 模型 | GPU | 整轮输出 tok/s | 未缓存输入 tok/s | 总 TPM | 首 token P50 / P95 | 单请求解码 P50 |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek | 8×MI300X | 2,644.56 | 26,445.63 | 1,745,411 | 13.49 / 78.22 s | 62.25 tok/s |
| DeepSeek | 8×MI308X | 1,877.68 | 18,776.82 | 1,239,270 | 9.88 / 71.48 s | 37.07 tok/s |
| GLM Flash | 8×MI300X | 1,815.62 | 18,156.24 | 1,198,312 | 8.76 / 88.57 s | 38.90 tok/s |
| GLM Flash | 8×MI308X | 1,119.20 | 11,192.01 | 738,673 | 11.98 / 162.18 s | 23.19 tok/s |

## 外部基线

InferenceX 的 C32 点使用 AgentX 轨迹。图中的 DeepSeek 正式点为 0909 检查点，GLM Flash 为同名模型。正式点的输入 P50 约 92K–114K，流式解码速率由中位 ITL 折算。橙色项为仍在审查的候选测试，存在请求错误。[DeepSeek 数据](https://inferencex.semianalysis.com/api/v1/benchmarks?model=dsv41flash) · [GLM Flash 数据](https://inferencex.semianalysis.com/api/v1/benchmarks?model=GLM-5.3-Flash) · [DeepSeek 候选](https://github.com/SemiAnalysisAI/InferenceX/pull/5046) · [GLM Flash 候选](https://github.com/SemiAnalysisAI/InferenceX/pull/5377)

Artificial Analysis 的 DeepSeek C64 点为四张 MI300X，单卡总吞吐计入输入和输出，包含缓存命中的输入。图中按相同 token 计数方式计算本方 C64 的单卡总吞吐。AA 的轨迹、稳态计时和本方的会话截止方式各异。[AA 榜单](https://artificialanalysis.ai/zh/hardware-inference-stack/datacenter?capacity-mode=throughput-per-accelerator) · [AA 方法](https://artificialanalysis.ai/methodology/agentperf)

![MI300X、MI308X 和公开基线的两款 Flash 模型对比](../../flash-external-benchmark-comparison-mi300x-mi308x.png)
