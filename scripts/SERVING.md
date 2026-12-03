# 在单机八张 MI300X 上启动 DeepSeek-V4.1-Flash-1017

本页重建原生 `sglang.bench_serving` 对照使用的两种服务。运行环境为 Linux x86-64、Docker、八张 gfx942 MI300X、ROCm 驱动和同机 GPU peer access。模型的 Engram 表放在主机内存，PD 会同时加载两个模型实例。请在同一套空闲 GPU 上依次运行两组，客户端均访问 `http://127.0.0.1:30000`。

| 配置 | 模型实例与并行 | 注意力、调度与 KV |
|---|---|---|
| `tp8_fp8` | 单实例 TP8、EP1，P/D 共置 | 有界 SWA replay，两个 indexer score budget 打开，静态显存比例 0.90。申请、实取 full KV 均为 3,801,088 tokens。 |
| `pd_fp8` 的 P | 前四张卡，TP4、EP1，交错 CP4 | 有界 SWA replay，SWA/full 比率 0.1，prefill score budget 打开，静态显存比例 0.90。申请 1,063,936，实取 836,352 full KV tokens。 |
| `pd_fp8` 的 D | 后四张卡，TP4、EP1，attention DP4，DP LM head | decode indexer score budget 打开，静态显存比例 0.94。申请、实取 1,063,936 full KV tokens。 |

两组均从 1017 checkpoint 加载。环境变量 `SGLANG_DSV4_FP4_DEQUANT=1` 选择将 FP4 experts 转为 FP8 的路径。模型与推测解码的 MoE runner 实测均为 Triton，KV dtype 解析为 `fp8_e4m3`。两组设置 DSpark block size 5，decode graph 最大 batch 为 64，运行槽上限为 64，禁用 prefill graph。上下文上限为 67,584，prefill chunk 和单次 prefill token 上限均为 8,192。索引计分、归一化和累加有各自的精度路径。实际分配的 KV 容量请读取本机启动快照的 `max_total_num_tokens`。完整 worker 环境和逐角色参数见配置文件。[实测配置](serving-profiles.json)

## 准备工件

从仓库根目录运行以下命令。主机需要 Python 3.9+、GNU tar、GNU patch、sha256sum 和 Docker。先准备实测镜像或其可验证的本地副本。启动和 Mooncake 构建均使用 `--pull=never`。以下镜像引用取自实测主机的 Docker image inspect。

| 工件 | 固定版本 |
|---|---|
| 模型 | `deepseek-ai/DeepSeek-V4.1-Flash-1017`，revision `08c8657f02291e11b6f6b63e0e16014f8e748518` |
| 服务镜像 | `lmsysorg/sglang@sha256:84615bde43049c4380587b267b0163455c4916173535cb1c3574fc3e9f35abcf` |
| Mooncake 编译镜像 | `rocm/sgl-dev@sha256:9c5b35eef1d68c86a986c5c489f79c3a0f4784ae8f6ecb2f5b0c3a3762b6c8e4` |
| SGLang Python 源码 | `b07c70112c175eb7ca3c157c7bbc7847cc398d7d` 加本仓 gfx942 移植 |

将完整模型快照、tokenizer、索引与索引引用的全部分片放到自己的模型目录。服务端会核对分片存在性。`MODEL_REVISION` 作为运行记录保存，快照的来源与分片完整性需在模型获取时核实。镜像内保留推理库、编译器和 router，通过只读挂载覆盖实测的 Python 树。[模型固定修订](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) · [SGLang 固定提交归档](https://github.com/sgl-project/sglang/archive/b07c70112c175eb7ca3c157c7bbc7847cc398d7d.tar.gz)

```bash
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017
export MODEL_REVISION=08c8657f02291e11b6f6b63e0e16014f8e748518
export SGLANG_SRC="$PWD/artifacts/sglang"
export MOONCAKE_OVERLAY="$PWD/artifacts/mooncake-overlay"
export CACHE_DIR="$PWD/artifacts/compile-cache"

bash scripts/prepare-sglang.sh /path/to/sglang-b07c70112c175eb7ca3c157c7bbc7847cc398d7d.tar.gz "$SGLANG_SRC"
bash scripts/build-mooncake.sh "$MOONCAKE_OVERLAY"
```

两个准备脚本使用新的目标目录。`SERVING_IMAGE` 和 `MOONCAKE_BUILD_IMAGE` 可指向本地已装的对应镜像。编译默认四个 CPU 作业，可用 `BUILD_JOBS` 改写。Mooncake 脚本使用编译镜像内固定提交、已配置的 HIP CMake 构建树，输出 CPython 3.12 扩展、指向服务镜像内 `libasio.so` 的链接和命名空间包入口。TP8 可省略 `MOONCAKE_OVERLAY`。保留该变量可还原实测的 Python 搜索路径。两组均使用可写的本地编译缓存。[补丁来源、许可证与哈希](../patches/README.md)

在服务镜像进行无 GPU 的扩展导入检查时，按服务进程的顺序先导入 Torch。此镜像直接先导入 Mooncake 后再导入其 allocator 会触发 LLVM 重复注册 `spirv-expand-step`。以下顺序已用实测扩展验证。

```bash
docker run --rm --pull=never --network none \
  -v "$MOONCAKE_OVERLAY:/mc:ro" -e PYTHONPATH=/mc --entrypoint python3 \
  "${SERVING_IMAGE:-lmsysorg/sglang@sha256:84615bde43049c4380587b267b0163455c4916173535cb1c3574fc3e9f35abcf}" \
  -c 'import torch; import mooncake.engine as e; import mooncake.allocator; assert e.__file__.startswith("/mc/"); print(e.__file__)'
```

## 启动、采集与切换

可先用 `--dry-run` 查看完整 CLI 和环境，无需 Docker 和 GPU。下列两次启动之间，先完成第一组客户端压测并停止其容器。每次测量使用独立目录。[客户端和指标说明](BENCHMARK.md)

```bash
python3 scripts/serve.py --mode tp8_fp8 --run-dir runs/native200-c64-tp8-fp8 --dry-run
python3 scripts/serve.py --mode tp8_fp8 --run-dir runs/native200-c64-tp8-fp8
# 按 BENCHMARK.md 运行 TP8 客户端并保存收据，然后释放服务
docker logs ds41-tp8-fp8-colocate > runs/native200-c64-tp8-fp8/server.log 2>&1
docker stop ds41-tp8-fp8-colocate
docker rm ds41-tp8-fp8-colocate

python3 scripts/serve.py --mode pd_fp8 --run-dir runs/native200-c64-pd-fp8-triton
# 按 BENCHMARK.md 运行 PD 客户端并保存收据，然后释放三个服务
for role in prefill decode router; do
  docker logs "ds41-pd-fp8-$role" > "runs/native200-c64-pd-fp8-triton/$role.log" 2>&1
done
docker stop ds41-pd-fp8-router ds41-pd-fp8-prefill ds41-pd-fp8-decode
docker rm ds41-pd-fp8-router ds41-pd-fp8-prefill ds41-pd-fp8-decode
```

在 TP8 模式下唯一的 HTTP 端点为 30000，分布式初始化使用 30100。PD 端口为 router 30000、P 30001、D 30002、bootstrap 30004、两个分布式初始化端口 30101 和 30102。Router 在健康的 P/D 注册后就绪。两组均核对实际模型名、TP/EP/CP/DP、MoE runner、DSpark 参数及 batch 容量。TP8 服务种子固定为 911396225，PD 沿用实测命令的自动初始化。客户端种子由压测程序单独设置。

两个 PD worker 都要看到同一份按相同顺序排列的八卡列表，默认 `GPU_IDS=0,1,2,3,4,5,6,7`。容器使用 host PID/IPC/network，允许 ROCr 通过基于主机 PID 的 exporter socket 导入对端分配。P 的逻辑起点为 0，D 为 4。控制面用回环 HTTP，KV 数据面使用 `MOONCAKE_PROTOCOL=hip` 的同机 GPU IPC。六个 C++ 文件的补丁修正跨进程导入子分配的偏移，`SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1` 让预填充各 CP rank 参与传输。Docker 至少需能暴露 `/dev/kfd`、`/dev/dri`，支持 host namespaces 与上述 peer 访问。

成功启动会写入 `requested-config.json`、`serving-provenance.json`、`containers.json`、`models.json`、`server-info.json`。PD 还写入 `registered-workers.json` 和 `prefill-server-info.json`、`decode-server-info.json`。显存差异采用各 worker 的实际快照。失败时驱动保留已创建容器最近 400 行日志，停止本次已创建的容器，供复查后按上述名称清理。启动阶段默认最多等待 3,600 秒，可用 `--timeout` 调整。
