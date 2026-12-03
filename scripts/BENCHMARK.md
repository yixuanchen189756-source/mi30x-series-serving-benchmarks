# 压测 200 条固定长度请求

工作负载使用 SGLang 原生流式 `POST /generate`。每条发送 50,000 个整数 token ID，生成 5,000 个 token；客户端最多同时持有 64 个请求。两组实验共用种子 42、相同顺序的 200 个输入和一个独立计时的预热请求。每组的正式输出总数应为 1,000,000。

## 启动客户端

先按[服务端说明](SERVING.md)启动其中一组服务，保存该组的 `requested-config.json` 和实际 worker 参数快照。使用能导入固定版本 SGLang 的 Python 环境运行客户端。`MODEL_PATH` 指向客户端能读取的 DeepSeek-V4.1-Flash-1017 权重和 tokenizer 目录。服务端与客户端使用同一份 tokenizer。若没有安装该版本的包，可将准备好的 SGLang 源码树的 `python` 目录加入 `PYTHONPATH`。这一版 ROCm 包在导入客户端时会查询设备属性，因此按原实验给客户端提供 ROCm 设备可见性。

在仓库根目录执行对应命令，每次只运行一组。运行下面第二条前，先按服务端说明切换部署。

```bash
python3 scripts/benchmark.py --mode tp8_fp8 --run-dir runs/native200-c64-tp8-fp8

python3 scripts/benchmark.py --mode pd_fp8 --run-dir runs/native200-c64-pd-fp8-triton
```

客户端默认访问本机 30000 端口。共置模式使用同一端口采集调度信息，PD 模式分别向 30001 和 30002 采集预填充和解码信息。其他部署可传 `--base-url`、`--worker-host`、`--ports` 和 `--served-model-name`。运行目录传入同组服务启动时使用的目录。已有压测回执或结果的目录会被拒绝，重复实验请创建新的运行目录。

客户端使用 `--backend sglang --dataset-name random-ids --tokenize-prompt --random-range-ratio 1`。固定版本客户端从每条请求的随机起点开始，沿词表递增并取模。1017 tokenizer 在这组数据上有 128,000 个基础词条。请求绕过文本重编码，温度为 0，忽略 EOS。预热使用第 0 条的完整输入，仅生成 32 个 token；随后直接开始正式计时。为复现实验，应对每个部署使用新启动的空缓存，并保留该预热产生的缓存。实际缓存命中写入每条请求的回执。

## 遥测和校验

默认每 3 秒读取一次各 worker 的 `/v1/loads?include=all` 和 AMD SMI 活跃率；主机需要可用的 `amdsmi` Python 包、ROCm runtime 及只读 sysfs 设备信息。脚本根据 HIP 设备编号把共置组的 GPU 0–7 或 PD 组的 GPU 0–3、4–7 分组。运行在没有本机 GPU 可见性的单独客户端时，可在 GPU 主机运行下列命令，让两个进程共享运行目录。正式客户端增加 `--external-sampler`，测试结束后对采样器发送 SIGINT。

```bash
python3 scripts/collect_runtime.py --mode pd_fp8 --run-dir runs/native200-c64-pd-fp8-triton
```

| 文件 | 内容 |
|---|---|
| `bench_result_50k_5k_c64.jsonl` | 官方整批耗时、输入/输出吞吐、TTFT、TPOT 和用于复核的长度/缓存数组 |
| `receipts/manifest.json` | 输入顺序和哈希；哈希覆盖完整小端 uint32 序列 |
| `receipts/receipts.jsonl` | 每个响应的终帧计数、HTTP 状态、结束原因、`[DONE]`、首帧时间和接收时间 |
| `receipts/audit.json` | 预热和 200 条正式请求的完整性、长度、ID 唯一性和成功数 |
| `gpu-runtime.jsonl` | 各角色队列、运行中请求、调度器累计计数和 GPU 采样值 |

回执采集对固定 `serving.py` 源文件做 SHA-256 校验，预期值为 `b127590c628327abe0b08a53d386acb6589e768e1ca7e396763a86c73f55d068`。它在内存中给原请求循环增加回执记录，并在原客户端写结果时仅保留数值指标和必要字段。输入 token ID 和生成正文只在运行进程中参与计算。正式请求必须逐条满足 HTTP 200、服务端终帧计数 50,000/5,000、`finish_reason.type=length` 以及收到 `[DONE]`。程序同时核对独立的请求序号和服务端 ID。[回执实现](native_receipts.py)

## 比较两组部署

```bash
python3 scripts/compare.py \
  --tp8 runs/native200-c64-tp8-fp8 \
  --pd runs/native200-c64-pd-fp8-triton \
  --out runs/comparison.json
```

若只完成一组，可运行 `python3 scripts/compare.py --only pd_fp8 --pd runs/native200-c64-pd-fp8-triton`，或对共置组使用 `--only tp8_fp8 --tp8 RUN_DIR`。单组模式在标准输出显示该组的 JSON。

整批输出吞吐的分母包含预填充、解码和最后一个请求的尾部。比较程序先验证主模型和 DSpark 草稿模型的 Triton MoE、专家加载转换开关、200 个正式输入的逐条哈希及两组各自的终帧计数。缓存命中逐条对照，差异按请求编号和 token 数报告。

实际客户端峰值按每个请求的开始及结束事件计算。官方客户端另有一秒分桶的并发指标，同一秒内先后结束和开始的请求可能同时计入该桶。服务端的运行请求取同一快照，TP8 读取单个共置调度器，PD 在四个解码 rank 上求和。连续 3、30、60 秒的峰值根据调度器累计解码计数之差和真实采样时长计算。计数会略过模式切换后的第一步等不连续步骤，采样也可能遗漏短暂峰值。另列第 20 至第 180 个完成事件之间的指标、每轮验证接受的输出 token 数及仅剩最后一个请求的耗时。[比较实现](compare.py)
