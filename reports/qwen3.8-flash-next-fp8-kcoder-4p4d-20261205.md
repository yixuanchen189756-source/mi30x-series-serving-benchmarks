# Qwen3.8-Flash-Next-FP8 在 8×MI300X 上的 4P4D KCoder 长程压测

2026 年 12 月 5 日，64 用户轮在首条成功请求达到 131,072 输入 token 时停止，整轮输出 **1,872.52 tok/s**，P+D 的 60 秒峰值为 **2,807.31 tok/s**。32 用户轮跑到首条成功请求达到 256,000 输入 token，整轮输出 **1,677.34 tok/s**，60 秒峰值为 **2,213.71 tok/s**。两轮复用同一组引擎和一份 **47.68 GiB** 主机 PLE 权重，共有 **18,380,124 token** 的 GPU KV 容量，测量期间两端均为零 KV 抢占。

## 服务与任务配置

服务器是单机 8×AMD Instinct MI300X（gfx942），vLLM 为 `0.33.0rc1.dev806+ga2bcb5657`，镜像 ID 为 `sha256:9c723ee8076c2e9a523f0f2eba334798261e3b7c0f34d4b02009d77918891b49`。P、D 各为一个 TP4 实例，模型权重保持原生 FP8 量化，计算类型为 BF16。两端使用 MTP3、前缀缓存、分块预填充、`FULL_AND_PIECEWISE` graph 和 64 个请求槽位，KV dtype 参数为 `auto`。模型使用原生 **262,144 token** 上下文，显存利用率参数均为 `0.95`。接口为纯文本，关闭 `enable_thinking`，工具调用解析器为 `qwen3_coder`。CPU KV 卸载关闭，共享 PLE 对主机权重的映射仍开启。[启动器](../scripts/flash-pd/qwen/launch.sh) · [TP4 算子调优](../scripts/flash-pd/qwen/tuning-tp4.md)

| 角色 | 物理卡 / ROCr 序号 | HTTP / NIXL 控制端口 | 单批 token 预算 | 调优 |
|---|---|---|---:|---|
| P `combined` | 0–3 / `2,3,1,0` | `32451` / `32551` | 24,576 | 长预填充阈值 8,192，INT4 QuickReduce 处理符合条件的 16–256 MiB payload，加载 P 的 TP4 FP8 MoE 表 |
| D | 4–7 / `6,7,5,4` | `32452` / `32561` | 8,192 | 加载独立的 TP4 MTP3 解码 FP8 MoE 表 |
| 代理 |  | `32453` |  | NIXL/UCX GPU KV 交接、P 本地解码溢出和会话亲和 |

两端通过相同的八卡 ROCr 枚举建立 UCX 连接，再分别绑定各自四卡。MoE 表查找形状为 `E=512,N=160,block_shape=[32,32]`。P、D 启动日志分别确认加载 `/opt/qwen-tp4-moe` 与 `/opt/qwen-d-moe`。P 表 SHA-256 为 `e20a6e4d83e15709804180013e25dc6c4b941ca474a72e35d76020fb1b788856`，D 表为 `1787c7d4ec4925fdbcd3677878fcb72443a399049ddc27fe85aa45039af87ddb`。[P 表](../scripts/flash-pd/tables/qwen-tp4-prefill/) · [D 表](../scripts/flash-pd/tables/qwen-tp4-decode-mtp3/) · [D 算子微测](kcoder-4p4d-20261205/qwen-tp4-decode-timing.json)

两轮都用 KCoder `2.0.63-271ba0227-657ac388` 从新会话开始执行多轮研究工单，上下文随对话和工具结果增长。64 用户运行原有 64 个任务，计划 1,258 轮。32 用户运行其中前 32 个任务，计划 626 轮。两轮各自使用新的 `cache_salt`，为每个任务生成稳定的路由标识。客户端本地和请求 `max_tokens` 上限均为 32,768，客户端预留输出空间 4,096，请求超时 900 秒。引擎的上下文上限仍约束长输入能生成的 token 数。

## 启动、策略切换与容量

P、D 和代理分别在 10:24:46.603、10:24:47.436、10:24:47.704 UTC 启动。冷、暖检索验收后，64 用户轮从 10:29:30.769 开始，测到首条达标成功流结束。控制器随即关停该轮 KCoder 客户端。代理在 10:43:34.325 热加载修订 2，32 用户轮于 10:43:35.551 开始。两轮之间延续原有 P、D 和代理进程。32 用户轮到达目标后关闭该轮客户端，服务继续运行。

| 轮次 | 实测策略修订 | D 运行请求触发阈值 | P 本地解码上限 | 单条 P 本地请求的 KV 预留 | 实测 P 本地在途峰值 |
|---|---:|---:|---:|---:|---:|
| 64 用户 | 1 | 48 | 16 | 3% | 16 |
| 32 用户 | 2 | 24 | 8 | 5% | 8 |

D 连续两个采样达到运行请求阈值或 GPU KV 高水位 90% 时触发。D 等待请求阈值为 0，KV 压力低水位为 85%。代理每约一秒采样，按 P 的预填充队列、正在交接的请求和 65% KV 准入预算决定是否接收新本地解码。近期在 P 成功执行的会话可保留 60 秒亲和。测量采样内 C64 全程为修订 1，C32 全程为修订 2。[64 用户策略](../scripts/flash-pd/kcoder-policy/c64/config.json) · [32 用户策略](../scripts/flash-pd/kcoder-policy/c32/config.json) · [代理实现](../scripts/vllm-gfx942/disagg_proxy_multiturn_sse_lf.py)

| 引擎 | TP0 日志中的每卡可用 GPU KV 显存 | GPU KV 容量（token） | 按 262,144 token 折算并发 |
|---|---:|---:|---:|
| P | 126.21 GiB | 8,994,017 | 34.31 |
| D | 131.71 GiB | 9,386,107 | 35.81 |
| P+D |  | **18,380,124** |  |

P、D 各自分配 GPU KV 池。容量之和用于记录整机配置，单个实例的请求仍受该实例的池容量约束。两轮采样中 CPU KV 存取计数与主机前缀缓存计数的增量均为零。

## 共享 PLE 与 GPU KV 传输验收

构建器从 checkpoint 的 128 个连续分片拼接一个 `F8_E4M3` 权重文件，形状为 320,001,536×160，大小为 **51,200,245,760 字节**，SHA-256 为 `b070f9644adf93794d8a1030584ab705809387e64396a9327a68fa3a3a6666b3`。正式服务使用 `/dev/shm/qwen38-fp8-shared-ple-v1` 的 tmpfs。P、D 的八个 TP worker 在 10:25:46–10:25:50 注册各自的行区间，日志均报 `dev=28 inode=270946`。每个 TP rank 映射 80,000,384 行、12,800,061,440 字节，同 TP rank 跨 P、D 复用同一文件页。GPU 通过 HIP 注册映射访问，scale 等小参数走原来的加载路径。[缓存构建器](../scripts/flash-pd/qwen/ple_shared_cache.py) · [ROCm 运行时](../scripts/flash-pd/qwen/shared_ple.py)

预检使用模型的 `/tokenize` 渲染聊天模板，再经代理的 `/v1/completions` 提交精确 token IDs。三条请求均通过预埋答案、输入 ID 回显、结束标记和 usage 核验。NIXL 完成计数每条增加四次，失败、通知失败和过期计数均无新增。

| 验收 | 输入 token | P / D 本地前缀命中（token） | D 外部 KV token | D 的 NIXL 接收字节 |
|---|---:|---:|---:|---:|
| 4 Ki 冷 | 4,096 | 0 / 0 | 4,095 | 392,618,752 |
| 50K 冷 | 50,000 | 0 / 0 | 49,999 | 2,972,484,352 |
| 50K 暖 | 50,000 | 49,600 / 49,600 | 399 | 166,314,752 |

三条请求的最后一个输入 token 均由 D 本地计算。50K 暖请求的 49,600 个 D 本地命中与收到的 399 个外部 KV token 分别计数。D 的 UCX 日志在 10:29:25 UTC 为四组 P→D GPU 匹配建立同机 `ucp_get*(multi)` 路径，显示 128 字节及以上采用 `zero-copy` 的 `rocm_ipc/rocm_ipc`，1–127 字节的协议表保留 `rocm_copy` 与主机暂存路径。该协议表与冷请求的四次 NIXL 完成及设备端 KV 计数共同验证了 GPU 直连数据路径。记录粒度为连接的协议选择和完成计数，未采集每次传输的物理链路计数或带宽。[验收脚本](../scripts/flash-pd/qwen/check-qwen-pd.py)

## 端到端输出吞吐

从该轮客户端开始发起请求计时，截止于首条成功达标请求流结束。累计输出吞吐以成功收据中的 `completion_tokens` 除以墙钟用时。60 秒峰值以 P、D 生成计数之和的滚动增量计算，包含在途请求已经生成的 token。

| 轮次 | UTC 计时窗口 | 用时（秒） | 成功 / 流式收据 | 路由 PD / P 本地 | 累计输入 token | 累计输出 token | 累计输出 tok/s | P+D 60 秒峰值 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C64 · 128 Ki | 10:29:30.769–10:43:32.758 | 841.99 | 3,278 / 3,278 | 3,205 / 73 | 213,451,593 | 1,576,644 | **1,872.52** | **2,807.31** |
| C32 · 256,000 | 10:43:35.551–11:08:43.170 | 1,507.62 | 3,656 / 3,657 | 3,385 / 271 | 461,567,006 | 2,528,785 | **1,677.34** | **2,213.71** |

C64 峰值窗口为 10:37:23.324–10:38:23.324 UTC，C32 为 10:47:29.641–10:48:29.641 UTC。C32 有一条 HTTP 200 流式收据在收到结束标记和完整 usage 前断开，由统计规则从成功吞吐剔除。两轮 D 接收的 NIXL 数据计数分别增加 793,486,630,656 和 839,917,995,008 字节。按采样窗口内 `accepted_tokens / draft_tokens` 计算，C64 的 MTP 接受率为 P 67.66%、D 70.86%，C32 为 P 71.65%、D 70.62%。[C64 统计](kcoder-4p4d-20261205/qwen-c64.json) · [C32 统计](kcoder-4p4d-20261205/qwen-c32.json)

## 单用户体验、上下文与解码负载

最后 60 秒内，各用户取最近一条有完整计时的成功请求并等权汇总。解码速率为 `(输出 token 数 − 1) / (请求用时 − 首 token 延迟)`。上下文以该窗口里的实际输入统计为准。

| 轮次 | 用户样本 | 输入 token P50 | 首 token 均值 / P50（秒） | 单用户解码均值 / P50（tok/s） |
|---|---:|---:|---:|---:|
| C64 · 128 Ki | 44 | 107,521 | 2.44 / **2.04** | 53.77 / **55.53** |
| C32 · 256,000 | 27 | 218,291 | 2.25 / **2.21** | 73.94 / **73.59** |

| 首次成功跨过的阈值 | 用户 | 完成 UTC | 输入 token | 路由 | 首 token（秒） | 单请求解码（tok/s） | 完成前 P 本地在途 / D 运行 |
|---|---|---|---:|---|---:|---:|---:|
| C64 · 65,536 | `session-01` | 10:31:38.649 | 69,290 | PD | 22.99 | 147.63 | 0 / 7 |
| C64 · 131,072 | `session-52` | 10:43:32.758 | **132,401** | PD | 3.38 | 64.78 | 4 / 49 |
| C32 · 65,536 | `session-12` | 10:45:21.320 | 68,840 | PD | 10.09 | 117.58 | 0 / 5 |
| C32 · 131,072 | `session-21` | 10:48:02.259 | 133,673 | P 本地 | 2.97 | 127.47 | 7 / 23 |
| C32 · 256,000 | `session-04` | 11:08:43.170 | **259,632** | PD | 2.97 | 85.90 | 0 / 20 |

C64 最终达标请求输出 105 token，缓存输入 121,600（91.84%）。C32 最终达标请求输出 83 token，缓存输入 253,600（97.68%）。D 运行数为引擎的 `num_requests_running` 采样，P 本地在途来自代理计数。快照取选定请求发出和流完成前最近一次采样，采样周期约三秒。

| 轮次 | P 本地在途 发出 / 完成 | D 运行 发出 / 完成 / 完成前 60 秒均值 | D 全轮运行峰值 | P GPU KV 发出 / 完成 | D GPU KV 发出 / 完成 | 全轮 GPU KV 峰值 P / D | KV 抢占 P / D |
|---|---:|---:|---:|---:|---:|---:|---:|
| C64 · 128 Ki | 4 / 4 | 52 / 49 / 48.25 | 62 | 9.81% / 10.47% | 57.31% / 53.72% | 34.19% / 60.26% | 0 / 0 |
| C32 · 256,000 | 0 / 0 | 24 / 20 / 23.90 | 30 | 7.27% / 11.90% | 53.63% / 47.35% | 25.77% / 61.82% | 0 / 0 |

两轮各执行一次。用户数、D 压力阈值、P 溢出预算和停测上下文均随轮次变化，结果反映两套实际服务配置下的用户体验。

## 复现与原始记录

在空闲八卡节点上预构建共享 PLE，并用各自的算子表启动 P、D。代理挂载一个独立策略目录，轮次之间替换该目录的 `config.json` 并用 `/health` 检查策略修订号。

```bash
launcher=scripts/flash-pd/qwen/launch.sh
export QWEN_MODEL_DIR=/data/nvme0/weights/Qwen3.8-Flash-Next-FP8
export QWEN_PLE_SHARED_DIR=/dev/shm/qwen38-fp8-shared-ple-v1
export QWEN_P4D4_GPU_MEMORY_UTILIZATION=0.95
export QWEN_P4D4_P_MOE_CONFIG_DIR="$PWD/scripts/flash-pd/tables/qwen-tp4-prefill"
export QWEN_P4D4_D_MOE_CONFIG_DIR="$PWD/scripts/flash-pd/tables/qwen-tp4-decode-mtp3"
export QWEN_P4D4_OVERFLOW_POLICY_DIR="$(mktemp -d)"
cp scripts/flash-pd/kcoder-policy/c64/config.json "$QWEN_P4D4_OVERFLOW_POLICY_DIR/config.json"
python3 -B scripts/flash-pd/qwen/ple_shared_cache.py --model-dir "$QWEN_MODEL_DIR" --out-dir "$QWEN_PLE_SHARED_DIR"
bash "$launcher" --p4d4 --kcoder-250k --shared-ple prefill combined
bash "$launcher" --p4d4 --kcoder-250k --shared-ple decode
bash "$launcher" --p4d4 --decode-overflow proxy
# 等待两端 /health 就绪，先验收，再开始 C64 KCoder 会话。
python3 -B scripts/flash-pd/qwen/check-qwen-pd.py --output qwen-shared-ple-recall.json
# C64 结束后，在已挂载目录内原子切换到 C32 策略。
cp scripts/flash-pd/kcoder-policy/c32/config.json "$QWEN_P4D4_OVERFLOW_POLICY_DIR/config.json.next"
mv "$QWEN_P4D4_OVERFLOW_POLICY_DIR/config.json.next" "$QWEN_P4D4_OVERFLOW_POLICY_DIR/config.json"
curl --noproxy '*' -fsS http://127.0.0.1:32453/health
```

本机研究 runner、采样器和两轮完整任务包位于 `/data/nvme0/weights/scripts/2026/12/04/glm-opencode-mi300x/`。每轮用对应控制目录的 `run.py` 启动与判定停测，用 `summarize-first-crossing.py` 复算。任务清单 SHA-256 分别为 `679a8ef81bc94558f1f275e5480cc5ffe1229bb3074fe40894d982b5f5cd9f71`（C64）和 `052618dd144f61e7a769ad4e30a97adb1e10be08176c6626cb82e8a327d6d21b`（C32）。

- `research-kcoder-qwen-c64-p4d4-128ki-gpu0950-overflow-d48-ple-shared-control/` 保存 `kcoder-plan.json`、`summary-through-128ki.json`、`first-crossings.json`、`qwen-initial-kv-capacities.log`、`qwen-shared-ple-recall.json` 和 P/D 计数器快照。
- `research-kcoder-qwen-c32-p4d4-256k-gpu0950-overflow-d24-ple-shared-control/` 保存 `kcoder-plan.json`、`summary-through-256k.json`、`first-crossings.json`、`overflow-switch.json` 和 P/D 计数器快照。
- 去掉 `-control` 后缀的同名目录保存逐请求 `model-requests.jsonl`。同名前缀的 `-runtime.jsonl` 保存两端和代理的时序样本。ROCm 设备映射、两份 MoE 表加载和 UCX 协议证据来自本轮容器 `qwen38-vllm-p4d4-prefill-combined-ctx262144-ple-shared` 和 `qwen38-vllm-p4d4-decode-dmoe-ctx262144-ple-shared` 的日志。
