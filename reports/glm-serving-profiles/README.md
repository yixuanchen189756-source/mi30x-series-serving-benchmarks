# GLM-5.3 系列最佳实测配置与镜像

以下记录均在单机八卡上取得。固定负载按整轮输出吞吐选取。完整版 GLM-5.3 的 KCoder 按每个用户数的单用户解码 P50 选取，Flash 的 KCoder 按整轮输出吞吐选取。原始镜像、vLLM 或 SGLang 参数、环境变量及挂载在部署记录中按实测容器列出。[MI300X 参数和挂载](mi300x-runtime.json) · [MI308X 参数和挂载](../kcoder-mi308x-20261206/runtime-config.json)

| 模型 | GPU | 负载 | 最佳部署 | 整轮输出 tok/s |
|---|---|---|---|---:|
| GLM-5.3 | MI300X | 8,192 入、1,024 出、C128、128 条 | TP8，分片索引器、Native HIP INT4 | 1,095.52 |
| GLM-5.3-Flash | MI300X | 冷随机 50K 入、5K 出、C64、200 条 | 双 TP4 | 1,815.62 |
| GLM-5.3-Flash | MI308X | 冷随机 50K 入、5K 出、C64、200 条 | 双 TP4 | 1,119.20 |
| GLM-5.3-Flash | MI300X | KCoder C64 至 128 Ki／C32 至 256,000 | 4P4D | 1,837.29／1,310.87 |
| GLM-5.3-Flash | MI308X | KCoder C64 至 128 Ki／C32 至 256,000 | 4P4D | 1,488.93／1,212.41 |

## 镜像

| 用途 | 镜像或标签 | 实测摘要 |
|---|---|---|
| 完整版固定负载 | `glm53-vllm:v0.34.0-gfx942-tp8-indexer-shard-native-qr` | 本地镜像 ID `sha256:58d9b9ee7c06da20c416788be70f924aa9da776e2f5ecf0ae008df9e5c2ee817` |
| 完整版 KCoder | `vllm/vllm-openai-rocm:nightly-rocm100-153dc046462c4724a9a4eb393cadd60169ed943c` | linux/amd64 manifest `sha256:c65f233b33d269f87336a1497e4ab53f3bf7659096c424586ad7a2065ecfa32b` |
| 完整版 SGLang C4 吞吐 | `lmsysorg/sglang:v1.0.0-rocm10-mi30x` | `sha256:5269b8c95150ba884e3750b8a334864649de33d44c69140edffa2b8fc1c51a44` |
| Flash，MI300X | `vllm/vllm-openai-rocm:v0.34.0` | 实测镜像 `sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7` |
| Flash，MI308X | vLLM 0.34.0 ROCm 归档镜像 | 本地镜像 ID `sha256:2a6642bc2e5a76f42145d816031dc518258902e22ebdf2b74f71ecf78a9f5574` |
| Flash，MI300X 兼容性复测 | `vllm/vllm-openai-rocm:v0.35.0` | linux/amd64 manifest `sha256:f31ea27127652b73551196363a2f25b6622f4415b63a9f004e23da0063c1ee5c` |

完整版固定负载镜像可从固定的 0.34.0 基础镜像重建。构建器对改动的源码做哈希校验，复测脚本检查调优表。其余配置的本地绑定文件保存在对应的主机归档或仓库中。复用时先核对挂载文件及镜像摘要。[完整版镜像构建与复测](../../scripts/glm53-tp8/README.md)

## 完整版 GLM-5.3

### MI300X 固定负载

- 单实例 TP8，显存利用率 0.90，FP8 E4M3 KV，最大上下文 202,752，128 个请求槽位，每步预填充预算 16,384。
- 使用 AITER 线性层和 MoE、gfx942 Triton FP8 预填充打分、跨 TP rank 分片索引器及 Native HIP QuickReduce。INT4 归约适用于 16–256 MiB 的消息。
- 此轮关闭 MTP 和前缀缓存，完成 128/128 条。首 token P50 为 33.28 秒，TPOT P50 为 83.26 ms。[原始测量与召回验收](../glm53-tp8-20261206/README.md)

### MI300X KCoder

使用 vLLM nightly `0.34.0rc1.dev398+g153dc0464`，TP8、MTP5、FP8 E4M3 KV、AITER 线性层和 MoE、Rust 前端，显存利用率 0.80，上下文 262,144，关闭共享专家融合。绑定实测的 gfx942 Triton 索引器模块及 AITER 预编译前缀注意力库。两份文件的目标路径和 SHA-256 见运行记录。

| 用户数 | 停测输入阈值 | 请求槽位 | AITER Lamport | 首 token P50（秒） | 单用户解码 P50（tok/s） |
|---|---:|---:|---|---:|---:|
| 1 | 131,072 | 8 | 默认 | 0.57 | 132.35 |
| 2 | 131,072 | 8 | 默认 | 0.83 | 102.71 |
| 4 | 131,072 | 8 | 默认 | 0.95 | 72.71 |
| 8 | 131,072 | 8 | 关闭 | 0.80 | 48.32 |
| 16 | 100,000 | 32 | 关闭 | 1.27 | 23.17 |

C8 轮有 7 位用户纳入体验统计。关闭 Lamport 的环境变量为 `AITER_CUSTOM_AR_DISABLE_LAMPORT=1`。SGLang 在相同 C4 任务和 128 Ki 截止口径下取得 248.93 整轮输出 tok/s，单用户解码 P50 为 61.71 tok/s。其配置是 TP8、FP8 E4M3 KV、显存静态比例 0.80、327,680 上下文、NEXTN，目标及草稿均使用已调优的 Triton MoE。限容 CPU 或 SSD 卸载的结果另有报告。[KCoder 用户体验和卸载结果](../../README.md#完整版-glm-53-的-mi300x-tp8-实测)

## GLM-5.3-Flash

### 冷随机吞吐

同一批 200 条冷随机请求在两台机器上逐条重放。双 TP4 的两个实例均启用 MTP5、96 请求槽位、262,144 上下文，批预算 24,576，单条长预填充阈值 8,192，KV dtype 为 `auto`。两个实例分别给 GPU 0–3 和 4–7，显存利用率为 0.82 和 0.90。Nginx 将请求分发给两个独立实例。

| GPU | MoE 及调优表 | TTFT P50 / P95（秒） | 单请求解码 P50（tok/s） |
|---|---|---:|---:|
| MI300X | Triton FP8 MoE，合并 P、D 参数表 | 8.76 / 88.57 | 38.90 |
| MI308X | AITER FP8 MoE，沿用原 P 的参数表 | 11.98 / 162.18 | 23.19 |

MI300X 两个实例使用 RCCL 归约、Python 前端、DS 卷积状态布局，关闭异步调度与 AITER 共享专家融合。实例端口为 31391/31392，网关为 31390。MI308X 双实例沿用 C64 的 P 端命令与挂载，移除 KV 连接器和 UCX/NIXL 环境项，实例端口改为 33651/33652，网关为 33650。[MI300X 合并 MoE 参数](E=288,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=%5B128%2C128%5D.json) · [MI300X 网关](mi300x-dual-tp4-nginx.conf) · [原始结果与负载指纹](../flash-mi30x-20261207/README.md)

MI300X 固定负载的 4P4D 最快一轮为 1,645.46 tok/s。该轮上下文 67,584，显存利用率双端 0.90，64 请求槽位，P/D 批预算 32,768/8,192，P 用 INT4 QuickReduce，D 用自定义归约和 MTP5 解码 MoE 表。[4P4D 固定负载对照](../flash-pd-20261204/README.md)

### KCoder 长程

两台机器均为 4P4D，P/D 各 TP4、显存利用率双端 0.95、MTP5、96 请求槽位、262,144 上下文。启用 GPU 前缀缓存和 NIXL/UCX。C64 采用 D48/P16，C32 采用 D24/P8。

| GPU | P/D 批预算 | P 长输入阈值 | P / D 通信及 MoE |
|---|---:|---:|---|
| MI300X | 24,576 / 8,192 | 8,192 | RCCL / 自定义归约，Triton FP8 MoE，分别挂载 P 和 D 参数表 |
| MI308X | 32,768 / 8,192 | 8,192 | RCCL / 自定义归约，AITER FP8 MoE，分别挂载 P 和 D 参数表。P 关闭 AITER FP8 Linear 和 hipBLASLt |

[MI300X 启动和调度](../glm-5.3-flash-kcoder-4p4d-aligned-20261205.md#复现) · [MI308X 运行记录](../kcoder-mi308x-20261206/README.md)

### vLLM 0.35.0 兼容性复测

MI300X 单 TP8、显存利用率 0.85、64 请求槽位、262,144 上下文、MTP5、Rust 前端和 AITER FP8 MoE。启动时关闭 JIT 预热，并把 gfx942 非分页 FP8 预填充打分切到镜像内置 Triton 实现。目标与草稿保留图捕获。四条 2,305–50,000 token 的回读均正确。同一冷随机负载通过 200/200，输出 **1,484.84 tok/s**，TTFT P50/P95 为 4.96/131.61 秒，单请求解码 P50 为 30.04 tok/s。整轮吞吐比 MI300X 双 TP4 最快配置低 18.22%。[启动参数与兼容模块哈希](mi300x-runtime.json)
