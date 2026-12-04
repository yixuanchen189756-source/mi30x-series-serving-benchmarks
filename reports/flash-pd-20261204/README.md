# Qwen 与 GLM 在 8×MI300X 上的长上下文 PD 压测

同一台八卡 MI300X 上，Qwen3.8-Flash-Next-FP8 的 6P2D 扩表组测到 **2,485.21 输出 tok/s**，比上一版高 **0.25%**。GLM-5.3-Flash 的 4P4D 在已有 MTP5 和 D 端 MoE 调优的基础上启用 P 端 INT4 QuickReduce，从 **1,514.11 提高到 1,645.46 输出 tok/s（+8.67%）**。再调六个 P 端密集 GEMM 形状，整批为 **1,615.42 tok/s（−1.83%）**。每个配置各测一轮，以下按同模型、同拓扑比较。

## 整批吞吐与逐请求延迟

下列各组都完成了 200/200 条请求，客户端峰值并发均为 64。每组共处理 1,000 万个输入 token，生成并验收 100 万个输出 token。下表中的吞吐仅计输出。

| 模型与配置 | 整批用时（秒） | 整批输出 tok/s | 首 token P50 / P95（秒） | 输出间隔 P50 / P95（ms） |
|---|---:|---:|---:|---:|
| Qwen 6P2D，MTP3 | 433.75 | 2,305.45 | 4.71 / 66.63 | 19.56 / 27.61 |
| Qwen 6P2D，MTP3，D 端调优 | 403.40 | 2,478.93 | 4.62 / 64.14 | 18.73 / 27.63 |
| Qwen 6P2D，MTP3，D 端扩展表 | 402.38 | **2,485.21** | 4.57 / 60.59 | 18.70 / 26.66 |
| GLM 4P4D，关闭 MTP | 929.78 | 1,075.52 | 6.22 / 160.17 | 47.31 / 47.61 |
| GLM 4P4D，MTP5 | 696.19 | 1,436.38 | 130.91 / 165.53 | 10.38 / 20.20 |
| GLM 4P4D，MTP5，D 端调优 | 660.45 | 1,514.11 | 134.29 / 163.21 | 9.72 / 18.88 |
| GLM 4P4D，原 D 表加 P 端 INT4 QuickReduce | 607.73 | **1,645.46** | 116.48 / 147.59 | 9.90 / 19.02 |
| GLM 4P4D，P 端 INT4 加密集 GEMM 调优 | 619.04 | 1,615.42 | 108.90 / 144.95 | 9.99 / 19.67 |

初版 D 端 MoE 调优使 Qwen 整批提高 7.52%。GLM 从关闭 MTP 改为 MTP5 后，整批提高 33.55%，输出间隔中位数缩短 36.93 ms。随后 D 端 MoE 调优进一步提高整批吞吐 5.41%。[Qwen 对照](qwen-6p2d/summary.json) · [Qwen 调优](qwen-6p2d-d-tuned/summary.json) · [GLM 对照](glm-4p4d/summary.json) · [GLM MTP5](glm-4p4d-mtp5/summary.json) · [GLM MTP5 调优](glm-4p4d-mtp5-d-tuned/summary.json)

## Qwen 的三个预填充副本与一个解码副本

Qwen 使用 vLLM `0.33.0rc1.dev806+ga2bcb5657`。六张 P 卡组成三个独立 TP2 副本，代理轮询分发，每条请求由其中一个副本完成预填充，再经 NIXL 将 KV 和混合模型状态交给同一组 TP2 解码卡。各轮三个 P 副本均分别完成 67、66、67 条请求，D 完成 200 条。模型采用 BF16 计算类型，路由专家使用 Triton FP8 W8A8，各组均启用 MTP3。[Qwen 启动器](../../scripts/flash-pd/qwen/launch.sh) · [对照收据审计](qwen-6p2d/receipt-audit.json) · [调优收据审计](qwen-6p2d-d-tuned/receipt-audit.json)

D 的 Triton MoE 参数表使用每秩 512 个路由专家、隐藏维 2,560、专家中间维分片 320、top-10 和 64×64 FP8 量化块。完整 MTP3 下，64 条请求的目标验证和首步草稿各处理 256 个 token 行，后两步各处理 64 行。初版单卡微测的 17 种行数中，10 种通过数值与配对计时门槛。240、248、256 行分别测得 1.096、1.096、1.073 倍算子加速。[初版分形状微测](qwen-moe-timing.json)

扩展表对 20 个遗漏尺寸补测并纳入其中 13 个，保留原先的高并发胜出配置。整批从 2,478.93 提到 2,485.21 tok/s，缩短 1.02 秒。中段从 3,030.03 提到 3,053.13 tok/s。P95 首 token 延迟从 64.14 秒降到 60.59 秒，P99 输出间隔从 32.98 ms 增至 40.55 ms。两轮 D 的 KV 字节数和本地命中相同，抢占为 3／4 次。[扩表结果](qwen-6p2d-d-extended/summary.json) · [扩表微测](qwen-d-extended-timing.json) · [中段数据](qwen-6p2d-d-extended/middle-20-80.json) · [扩展参数表](../../scripts/flash-pd/tables/qwen-tp2-decode-mtp3-extended/)

三个正式组的 P 端本地缓存命中均为 **0**，D 端本地命中均为 **49,600 token**。D 均接收 **9,950,200 个外部 KV token、312,466,099,200 字节、400 个完成传输句柄**，NIXL 错误增量为零。初版调优将中段输出从 2,969.80 提至 3,030.03 tok/s（+2.03%），D 抢占由 4 次降至 3 次。该轮整批增幅同时包含初始填充与末尾排空的变化。[对照采样](qwen-6p2d/runtime-summary.json) · [初版调优采样](qwen-6p2d-d-tuned/runtime-summary.json) · [对照中段](qwen-6p2d/middle-20-80.json) · [初版调优中段](qwen-6p2d-d-tuned/middle-20-80.json)

## GLM 的 MTP5 与解码端 MoE 调优

GLM 使用 vLLM `0.34.0`，预填充和解码各用一个 TP4 实例。vLLM 官方配方在选择 MI300X 和投机解码时给出的 TP8 命令使用 MTP5，同页的单节点 TP4 + TP4 PD 示例也将 P、D 都设为 5。本机沿用已验证的 gfx942、NIXL 配置，在两个实例上同步调整草稿深度，以匹配 KDA 卷积状态与压缩索引尾部缓存的布局。[官方 MI300X MTP5 配方](https://recipes.vllm.ai/zai-org/GLM-5.3-Flash.md?hardware=mi300x&features=tool_calling,reasoning,spec_decoding) · [本机 GLM 启动器](../../scripts/flash-pd/glm/launch.sh)

最初两轮 MTP5 的预填充配置相同。第二轮为 D 加载专属 FP8 MoE 表。GLM 的 288 个路由专家各使用 4,096 隐藏维、每秩中间维 512、top-8 和 128×128 量化块。MTP5 稳态验证最多处理每条请求 6 行。单卡微测的 17 种行数中有 10 种采用新参数，114–156 行的配对中位加速约 1.19–1.20 倍，384 行为 1.17 倍。两款模型的微测均以 GPU 事件计时，覆盖专家行对齐、gate/up 与 down 两次矩阵乘法。输入已量化，路由、激活、量化与跨卡通信的开销由整机压测反映。[GLM 分形状微测](glm-moe-timing.json)

三轮中段输出速率依次为 **1,316.30、1,684.68、1,697.11 tok/s**。在两个 MTP5 实验之间，中段提高 0.74%，整批提高 5.41%。D 端草稿接受率从 77.37% 变为 80.11%，含 bonus 的平均接受长度从 4.87 变为 5.01。调优组中段 P 平均排队 40.39 条请求，D 平均运行 18.59 条。三个实验正式轮的抢占次数均为零。每轮只测一次，无法从整批差值单独估计内核计时、草稿接受率和排空时间各自的贡献。[关闭 MTP 的采样](glm-4p4d/runtime-summary.json) · [MTP5 采样](glm-4p4d-mtp5/runtime-summary.json) · [调优采样](glm-4p4d-mtp5-d-tuned/runtime-summary.json) · [关闭 MTP 的中段](glm-4p4d/middle-20-80.json) · [MTP5 中段](glm-4p4d-mtp5/middle-20-80.json) · [调优中段](glm-4p4d-mtp5-d-tuned/middle-20-80.json)

## GLM 的 P 端 INT4 和密集 FP8 GEMM

两个新实验保留 TP4 预填充、TP4 解码、MTP5 和原 D 端专家表。P 每轮总预算保持 **24,576**，单条长请求的分块阈值保持 **8,192**。第一组把 P 的 TP 归约从仅使用 RCCL 改为启用 INT4 QuickReduce 的分派。符合条件的 BF16 大载荷走 FlyDSL INT4，其余按 vLLM 原有顺序回退。四卡微测在 63、126、189 MiB 下分别从 **0.90、1.77、2.65 ms** 降到 **0.32、0.65、0.97 ms**。INT4 有损归约的采样相对平方误差约为 0.012。两组各通过 8 项检索，覆盖压缩 KV 的边界和 50K 检索。[通信微测](glm-p-collective.jsonl) · [INT4 结果](glm-4p4d-p-int4/summary.json) · [INT4 收据](glm-4p4d-p-int4/receipt-audit.json)

第二组沿用 INT4，只给 P 增加两份 AITER Triton 配置。正式轮实际出现的 `M=23,503、23,966、24,429`，分别对应 `(N,K)=(4096,3072)` 和 `(1024,4096)`。单卡图回放中，这六个形状通过 FP32 参照抽查，新分块相对默认快 **1.93–2.85 倍**。其它形状仍选用原来的分块。另做了五个 P 端路由专家尺寸的候选微测，原专家表保持用于这两次正式对照。[密集 GEMM 微测](glm-p-dense-timing.jsonl) · [P 专家微测](glm-p-moe-timing.json) · [密集 GEMM 参数表](../../scripts/flash-pd/tables/glm-prefill-dense/)

| 指标 | RCCL + 原 D 表 | P 端 INT4 | INT4 + P 端密集 GEMM |
|---|---:|---:|---:|
| P 交付完 200 条（秒） | 595.94 | 539.76 | **526.28** |
| P 交付完到末条输出（秒） | **64.51** | 67.97 | 92.76 |
| 中段输出 tok/s | 1,697.11 | 1,850.93 | **1,893.95** |
| 中段平均 P 等待（条） | 40.39 | 38.33 | **36.03** |
| MTP 草稿接受率 | 80.11% | **81.86%** | 79.33% |

密集 GEMM 组比 INT4 组提前 **13.48 秒**交付全部预填充，随后 D 的排空时间增加约 **25 秒**，整批吞吐下降 **1.83%**。两轮 P、D 各本地命中 49,536 token，D 均接收 **9,950,264** 个外部 KV token、**543,101,794,304** 字节和 **800** 个传输句柄，传输错误和抢占均为零。整批排空时间与草稿接受率的关系需要复测。[INT4 中段](glm-4p4d-p-int4/middle-20-80.json) · [GEMM 中段](glm-4p4d-p-int4-dense/middle-20-80.json) · [GEMM 结果](glm-4p4d-p-int4-dense/summary.json) · [GEMM 收据](glm-4p4d-p-int4-dense/receipt-audit.json)

## 工作负载、计时与验收

- **固定输入。** 使用同一份含 200 条输入指纹的清单，每条 50,000 个 token ID，清单 SHA-256 为 `5af80706c3bc3e23ae0fb6b7b64390ef8e5021aefc6d1b676ec1266493e9a8d1`。每轮先用第一条输入预热，输出 32 个 token。预热与正式轮共用新生成的缓存盐，预热用时排除在正式批次之外。相同 token ID 在两个模型的词表中可以表示不同文本，模型内 A/B 使用相同输入。
- **整批输出吞吐。** 客户端通过代理向流式 `/v1/completions` 提交原始 token ID，温度为 0，忽略 EOS，最多保持 64 条在途请求。每条都要求回显原输入、返回 5,000 个输出 ID、服务端 usage 一致、结束原因是长度且收到流末尾。吞吐等于 1,000,000 个验收输出 token 除以客户端从开始派发到最后一条收完的墙钟秒数。
- **延迟与中段。** TTFT 从发起请求算到第一个输出 token，包含排队、预填充和跨卡交接。TPOT 是每条请求的 `(总耗时 − TTFT) / 4,999`，使用 200 个逐请求值求 P50/P95。中段以 D 端累计生成量穿过 20% 和 80% 的时刻为界，用采样点线性插值，再以 600,000 个输出 token 除以该段时间。D 草稿接受率按采样窗口内接受 token 数除以提出 token 数计算。
- **答案与传输。** 合成压测逐条校验长度、指纹和流式收据。语义验收另行执行。三个 Qwen 配置各通过七条植入式检索，覆盖三个 P 的冷请求和同一 P 的 50K 冷、暖请求。GLM MTP5 各配置通过八条精确答案校验，输入含 2,305–2,308、2,319–2,321 和 50,000 个 token，覆盖压缩索引缓存边界。正式轮还独立核对两阶段成功数、D 的外部 KV token 与 NIXL 完成量。设备侧外部 KV token 记录了 P→D 传输，前缀复用量应查看各角色的 `local_cache_hit`。[GLM 对照审计](glm-4p4d/receipt-audit.json) · [GLM MTP5 审计](glm-4p4d-mtp5/receipt-audit.json) · [GLM 调优审计](glm-4p4d-mtp5-d-tuned/receipt-audit.json)

复现时，先用对应模型的检索程序核验正确性，再从流式客户端重放正式工作负载，用采样器记录各个 P 和 D 的指标。每个配置目录均附逐请求收据，保留输入、输出指纹和延迟。可用同机的 DeepSeek 已归档收据交叉核对 200 个输入指纹。[Qwen 七条验收](qwen-6p2d-d-tuned/acceptance.json) · [GLM 缓存边界验收](glm-4p4d-mtp5-d-tuned/smoke.json) · [GLM 长检索验收](glm-4p4d-mtp5-d-tuned/recall50k.json) · [正式压测客户端](../../scripts/flash-pd/bench-pd-screen.py) · [采样器](../../scripts/flash-pd/sample-screen.py) · [DeepSeek 原始对照收据](deepseek-reference/request-receipts.jsonl)

## 复现本次改动

Qwen 按 `combined` 启动三个 P 副本和代理后，在仓库根目录用扩展表启动 D。

```bash
QWEN_P6D2_D_MOE_CONFIG_DIR="$PWD/scripts/flash-pd/tables/qwen-tp2-decode-mtp3-extended" \
  bash scripts/flash-pd/qwen/launch.sh decode combined
```

GLM 在仓库根目录指定本地模型目录，用已验证的原 D 表和 P 端 INT4 启动。

```bash
export GLM_MODEL_DIR=/absolute/path/to/GLM-5.3-Flash
GLM_PD_P_QUICKREDUCE_INT4=1 bash scripts/flash-pd/glm/launch.sh --mtp 5 prefill combined
GLM_PD_D_MOE_CONFIG_DIR="$PWD/scripts/flash-pd/tables/glm-decode-mtp5" \
  bash scripts/flash-pd/glm/launch.sh --mtp 5 decode combined
bash scripts/flash-pd/glm/launch.sh --mtp 5 proxy
python3 scripts/flash-pd/glm/measure-arm.py combined --mtp 5 --decode-tuned \
  --p-quickreduce-int4 --n200 --out results/glm-p-int4
```

复现密集 GEMM 对照时，在 P 的启动命令同时设置 `GLM_PD_P_DENSE=1`，并为测量命令加 `--p-dense` 和新的输出目录。两个预填充配置共用同一组 GPU 和端口，应分别运行。[GLM 启动器](../../scripts/flash-pd/glm/launch.sh) · [GLM 测量与验收](../../scripts/flash-pd/glm/measure-arm.py)
