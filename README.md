# DeepSeek-V4.1-Flash-1017 在 8×MI300X 上的 FP8 推理压测

在同一台 8×AMD Instinct MI300X（gfx942）上，对比 SGLang 的两种部署。共置组用八张卡同时承担预填充和解码，分离组用四张卡预填充、四张卡解码。两组的路由专家均在加载时从 FP4 转成块量化 FP8，主模型和 DSpark 草稿模型都使用 Triton MoE。

**整批输出吞吐**为 4P4D **1,269.76 token/s**、TP8 **703.11 token/s**，4P4D 高 **80.6%**。连续 60 秒的最高解码速率则分别为 **1,563.97** 和 **2,219.79 token/s**。两组各完成 200/200 条，逐请求输入及缓存命中一致。

[完整压测报告](reports/benchmark.md) · [两组结果 JSON](reports/comparison.json)

| 实验条件 | 设置 |
|---|---|
| 模型 | DeepSeek-V4.1-Flash-1017 |
| 客户端 | SGLang 原生 `/generate`，流式返回 |
| 工作负载 | 200 条固定长度的随机 token ID 请求，种子 42 |
| 单条请求 | 50,000 个输入 token，5,000 个输出 token |
| 最大在途请求 | 64 |
| 输出吞吐口径 | 1,000,000 个由服务端终帧核实的输出 token ÷ 正式批次用时 |
| 精度和缓存 | FP8 专家、FP8 KV、FP8 预填充索引打分；预热 1 条，独立于正式计时 |

## vLLM 4P4D 复测

同一台 8×MI300X 上，vLLM 0.34.0 的 4P4D 组合优化在 **200 条、C64、50K 输入 / 5K 输出**下完成全部请求，整批输出 **2,371.58 token/s**。相比只调整 P 端长请求分块的 **1,478.02 token/s**，提升 **60.5%**，P95 首 token 延迟从 **170.63 秒**降到 **77.42 秒**。

优化配置通过 50K 冷、温检索验证，以及峰值并发 16 的 **20/20 条**实际聊天任务。逐题核对答案和 Unicode 输出，未观察到乱码。[优化策略 HTML](reports/vllm-mi300x-optimizations.html) · [vLLM 实测报告](reports/vllm-mi300x-pd.md) · [结果 JSON](reports/vllm-mi300x-pd.json) · [vLLM 启动和验收脚本](scripts/vllm-gfx942/)

## 复现

1. 根据[服务端说明](scripts/SERVING.md)准备本地模型、固定版本源码、gfx942 补丁和运行镜像。两组顺序使用同一套八卡资源。
2. 根据[客户端说明](scripts/BENCHMARK.md)运行原生压测、采样调度器和 GPU 指标，保留每条请求的终帧收据。
3. 根据[压测报告](reports/benchmark.md)比较整批输出吞吐、连续 60 秒解码峰值、实测并发和延迟。请求数与客户端上限相同，实际同时解码的数量由服务端调度决定。

仓库中的数值汇总可以直接查看。原始权重、提示和生成正文留在运行机器上。[索引器打分的本机验证](indexer/README.md)
