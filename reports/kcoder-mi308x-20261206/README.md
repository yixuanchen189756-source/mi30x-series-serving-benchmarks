# MI308X 三模型的 KCoder 长程实测

2026 年 12 月 6 日，单机 8×AMD Instinct MI308X，`gfx942`，每卡 80 CU。三款模型均用 vLLM，客户端为 KCoder 2.0.63，走 app-server。各模型分别做 64 用户和 32 用户两轮，首个成功请求达到输入阈值时停测。64 用户阈值为 131,072 token，32 用户阈值为 256,000 token。六轮均达到对应阈值。

| 模型 | 用户数 | 部署 | 首个达标输入（token） | 用时（秒） | 成功请求 | 整轮输出（tok/s） | 60 秒峰值输出（tok/s） | 停测前 60 秒输入 P50（token） | 首 token P50（秒） | 单用户解码 P50（tok/s） |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4.1-Flash-1017 | 64 | 双 TP4/EP4 | 131,752 | 565.61 | 1,363 | 1,365.79 | 1,770.58 | 91,631.5 | 1.91 | 27.55 |
| GLM-5.3-Flash | 64 | 4P4D | 131,141 | 1,386.28 | 2,194 | 1,488.93 | 1,948.76 | 103,564 | 1.76 | 30.27 |
| Qwen3.8-Flash-Next-FP8 | 64 | 四路 TP2 | 131,904 | 534.71 | 2,517 | 2,257.75 | 3,636.69 | 98,695.5 | 1.31 | 60.57 |
| DeepSeek-V4.1-Flash-1017 | 32 | 双 TP4/EP4 | 256,289 | 2,357.78 | 2,528 | 1,309.09 | 1,638.86 | 219,390 | 1.89 | 43.80 |
| GLM-5.3-Flash | 32 | 4P4D | 257,903 | 2,798.53 | 2,744 | 1,212.41 | 1,529.86 | 221,634 | 2.24 | 46.42 |
| Qwen3.8-Flash-Next-FP8 | 32 | 四路 TP2 | 256,741 | 1,135.62 | 3,823 | 2,255.58 | 2,764.68 | 226,560 | 1.02 | 91.30 |

![MI308X 的六轮 KCoder 压测结果](kcoder-results.png)

## 与 MI300X 比较

| 模型 | 64 用户整轮输出相对 MI300X | 32 用户整轮输出相对 MI300X |
|---|---:|---:|
| DeepSeek-V4.1-Flash-1017 | 70.39% | 86.26% |
| GLM-5.3-Flash | 81.04% | 92.49% |
| Qwen3.8-Flash-Next-FP8 | 120.57% | 134.47% |

对照为仓库已有的 [MI300X 三模型 4P4D 长程实测](../vllm-mi300x-kcoder-4p4d-summary-20261205.md)。使用对应模型、并发和停测阈值。每轮的客户端版本、任务清单 SHA-256 及对照文件见结果 JSON。两端的部署拓扑、路由、客户端传输和算子配置可能不同，表中比值反映各自部署配置的实际端到端结果。

## 调优配置

### DeepSeek-V4.1-Flash-1017 · 双 TP4/EP4 共置

- GPU 0–3 和 4–7 各跑一个 TP4/EP4 实例，每组都做 Prefill 和 Decode。NGINX 用 `least_conn` 分流。每实例显存比例为 0.90，最多 32 条序列，服务上下文 600,000 token。六轮测试统一使用 262,144-token 的客户端上下文预算。
- 路由专家用 FP8 和 AITER MoE，关闭 AITER 共享专家融合。沿用生产双 TP4 的小批次 FP8 MoE 调整，匹配的形状上 `block_m=16` 的启用门槛从 192 降到 42 个 token 行。专家按校准表放置，预填充算子加载 PyTorch TunableOp 表。归约使用 INT4 QuickReduce，记录的量化起始阈值为 8 MiB。
- Prefill 批预算和长请求阈值都为 24,576 token，调度间隔 16。保留 SWA bounded replay、Engram CPU offload 和两组 CPU／内存 NUMA 绑定。使用 DSpark 5 token 草稿，概率采样、分块拒绝采样、固定验证，并用 `FULL_DECODE_ONLY` 图。
- 小批 MoE 与调度间隔的收益来自此前的组合对照，本次报告提供两轮 KCoder 端到端结果。 [此前调优和对照](../vllm-mi308x-deepseek.md) · [专家放置](deepseek-expert-placement.json) · [TunableOp 表](deepseek-prefill-tunableop.csv) · [NGINX 配置](deepseek-nginx.conf)

### GLM-5.3-Flash · 4P4D

- GPU 0–3 做 Prefill，4–7 做 Decode，两端各 TP4，显存比例均为 0.95，上下文 262,144 token，每端引擎允许 96 条序列。保留 MTP5、前缀缓存，KV 经 NIXL／UCX 在 GPU 间交接。
- P 把总批预算从 24,576 增至 32,768 token，单请求长 Prefill 阈值维持 8,192。路由专家使用 AITER FP8 MoE，关闭 AITER FP8 Linear 路径，并把 BF16 BLAS 偏好切离 hipBLASLt。P 的启动命令还禁用了 vLLM custom all-reduce。D 的批预算为 8,192 token，使用 AITER MoE。P、D 各自挂载 FP8 MoE 参数表。
- 允许 P 在 D 高负载时本地解码。64 用户策略的 D 运行阈值为 48，P 本地上限为 16，实际 P 完成 223/2,194 条。32 用户对应 24/8，P 完成 401/2,744 条。两轮均通过 50K 检索验收。 [P 算子表](glm-prefill-moe.json) · [D 算子表](glm-decode-moe.json) · [64 用户路由策略](glm-c64-policy.json) · [32 用户路由策略](glm-c32-policy.json)

### Qwen3.8-Flash-Next-FP8 · 四路独立 TP2

- GPU 0–1、2–3、4–5、6–7 各跑一个 TP2 实例，各自承担 Prefill 和 Decode。NGINX 用 `X-PD-Session-ID` 做一致性哈希，多轮会话尽量留在同一实例复用前缀缓存。
- 每实例显存比例 0.90、最多 32 条序列、上下文 262,144 token。启用 MTP3、前缀缓存及 AITER MoE。Prefill 总批预算 32,768 token，长请求阈值 8,192 token，调度间隔 16。Engram 的 `cpu_offload` 为 `false`。
- 使用 INT4 QuickReduce，阈值 16 MiB，关闭 AITER custom all-reduce。四路加载同一份 80-CU FP8 MoE 参数表。表内 TP2 形状为 32,768 token、隐藏维度 2,560、专家中间维度 384、512 个专家、top-k 10，`block_m=32`，单阶段内核。50K 检索经同一网关通过。 [80-CU MoE 参数表](qwen-fp8-moe.csv) · [NGINX 配置](qwen-nginx.conf)

三套镜像 ID、GPU 分配、Docker 参数、挂载校验值和 GLM／Qwen 检索验收见 [运行配置](runtime-config.json)。

## 计时与原始证据

- 整轮输出等于停测前完整成功 SSE 回执的 `completion_tokens` 总量除以墙钟用时。生成 token 使用 API 用量口径。回执要求 HTTP 200、拿到 usage 和 SSE 完成标记，且请求无报错或客户端断线。
- 60 秒峰值用全部引擎的累计生成计数求和，按采样点线性插值后求任意连续 60 秒窗口的最大平均值。引擎计数和成功回执分别用于峰值和整轮吞吐。
- 停测前 60 秒的用户体验指标按各用户最后一条符合条件的完整回执等权统计。单用户解码速度为 `(completion_tokens - 1) / (latency_s - ttft_s)`。JSON 中保留参与末窗统计的用户数。
- 从 MI308X 的原始回执和引擎计数重新计算后，六轮的输入达标值、成功请求、用时、整轮输出、峰值及末窗 P50 均与图表一致。发布的逐条文件保留重算所需的结构化数据和原始文件 SHA-256。

| 模型 | 64 用户 | 32 用户 |
|---|---|---|
| DeepSeek-V4.1-Flash-1017 | [结果](deepseek-c64.json) · [逐请求回执](deepseek-c64-request-receipts.jsonl) · [引擎计数](deepseek-c64-engine-samples.jsonl) | [结果](deepseek-c32.json) · [逐请求回执](deepseek-c32-request-receipts.jsonl) · [引擎计数](deepseek-c32-engine-samples.jsonl) |
| GLM-5.3-Flash | [结果](glm-c64.json) · [逐请求回执](glm-c64-request-receipts.jsonl) · [引擎计数](glm-c64-engine-samples.jsonl) | [结果](glm-c32.json) · [逐请求回执](glm-c32-request-receipts.jsonl) · [引擎计数](glm-c32-engine-samples.jsonl) |
| Qwen3.8-Flash-Next-FP8 | [结果](qwen-c64.json) · [逐请求回执](qwen-c64-request-receipts.jsonl) · [引擎计数](qwen-c64-engine-samples.jsonl) | [结果](qwen-c32.json) · [逐请求回执](qwen-c32-request-receipts.jsonl) · [引擎计数](qwen-c32-engine-samples.jsonl) |
