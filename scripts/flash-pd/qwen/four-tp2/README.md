# MI300X 四路 TP2 Qwen3.8-Flash-Next-FP8

8 张 MI300X（gfx942）组成四个 TP2 副本，分别完成预填充和解码。各副本提供 262,144-token 上下文、32 条请求槽位、0.90 显存比例、32,768-token 批预算和 8,192-token 长输入分块阈值。使用 MTP3、前缀缓存、预填充调度间隔 16，以及 vLLM 的 Triton FP8 MoE 默认参数。启动器按本机 KFD PCI 拓扑把相邻 SMI 卡对映射到 ROCr 序号。

八个 TP 进程通过 HIP 注册同一个 tmpfs PLE 文件，各副本的两张卡分别映射前、后两段，每段 160,000,768 行。PLE 文件总计 51,200,245,760 字节，使用 FP8，跨四个副本保留一份物理存储。NGINX 按 `X-PD-Session-ID` 一致性哈希，流式响应通过 `X-Qwen-Replica` 标识上游。

## 启动

准备八张空闲 MI300X、本地 Qwen FP8 检查点、Docker、ROCm、NGINX、Python 3、`jq`、`ss` 和 `flock`。默认共享目录位于 `/dev/shm`，构建前至少留出 51,200,245,760 字节可用空间。使用下列固定镜像，或从已有的镜像存档载入相同 ID。

```bash
docker pull vllm/vllm-openai-rocm@sha256:9c723ee8076c2e9a523f0f2eba334798261e3b7c0f34d4b02009d77918891b49

export QWEN_MODEL_DIR=/path/to/Qwen3.8-Flash-Next-FP8
serving=scripts/flash-pd/qwen/four-tp2
bash "$serving/launch.sh" --plan
bash "$serving/launch.sh" --prepare
bash "$serving/launch.sh" --start
mkdir -p results/qwen-four-tp2
bash "$serving/launch.sh" --verify | tee results/qwen-four-tp2/shared-ple.json
bash "$serving/gateway.sh" start
```

副本监听本机端口 33351–33354，KCoder 使用网关 `http://127.0.0.1:33350/v1`。首次加载包含 checkpoint 读取和 GPU 图捕获。启动器使用仓库中已有的 [PLE 构建器](../ple_shared_cache.py) 和 [镜像钩子](../install_shared_ple.py)，已构建的缓存通过 checkpoint 身份与文件元数据校验后复用。

可用 `QWEN_PLE_SHARED_DIR` 指定共享目录，用 `QWEN_TP2_CACHE_ROOT` 指定镜像补丁和副本缓存，用 `QWEN_TP2_STATE_DIR` 指定启动锁和 NGINX 运行目录，用 `QWEN_NGINX_BIN` 指定 NGINX 可执行文件。默认缓存和运行目录分别遵循 `XDG_CACHE_HOME` 和 `XDG_STATE_HOME`。

## INT4 QuickReduce

同一对 MI300X GPU 上使用 16 条固定请求、并发 16、每条 50,000 输入 token 和 512 输出 token，保留 Triton FP8 MoE、MTP3 和共享 PLE。两组各完成 16/16 条，均通过 8K 和 50K 冷暖检索。

| 配置 | 整批输出 tok/s | 首 token P50 / P95 | 输出间隔 P50 |
|---|---:|---:|---:|
| Triton | 84.39 | 51.42 / 88.85 秒 | 79.58 ms |
| Triton + INT4 QuickReduce | **89.62** | **47.79 / 83.80 秒** | **76.30 ms** |

`triton-int4` 使用 16 MiB 量化起始阈值和 256 MiB 载荷上限，BF16 载荷走 FlyDSL。两种配置各有独立容器名与缓存目录，使用同一组端口和共享 PLE 文件。在空闲八卡上设置下列配置，再按上面的步骤启动与验收。`--verify` 会核对启动日志中的 INT4 派发。

```bash
export QWEN_TP2_PROFILE=triton-int4
bash "$serving/launch.sh" --plan
```

80 用户长程结果和四路容量数据对应默认的 `triton` 配置。上表记录单 TP2 的定长请求对照。

## 验收

`--verify` 等待四个 API 就绪，核对调度间隔以及四个容器和八个 TP rank 所见的设备号与 inode，再检查每个副本拥有两段完整的行区间。以下脚本验证 64 个会话在三轮中的路由一致性，随后验证四个副本各自的 50K 冷暖检索以及经过网关的同会话检索。

```bash
python3 -B "$serving/check_gateway.py" --output results/qwen-four-tp2/routes.json
python3 -B "$serving/check_gateway_recall.py" --direct-replicas \
  --output results/qwen-four-tp2/direct-recall-50k.json
python3 -B "$serving/check_gateway_recall.py" \
  --output results/qwen-four-tp2/gateway-recall-50k.json
```

检索使用精确的 50,000 个输入 token，核对答案、SSE 结束标记、请求用量及冷暖前缀命中。网关检索同时验证冷暖请求落到同一个副本。
