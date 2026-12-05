# GLM-5.3-Flash · KCoder 长程 64 用户

这份配置对应 2026-12-05 在 8×MI300X 上的 4P4D 测量。P 使用设备 0–3，D 使用设备 4–7，各为 TP4。两端均使用 MTP5、0.975 显存利用率参数、96 个请求槽位和 294,912 token 上下文上限，允许图像输入。P 使用 INT4 QuickReduce、每卡 92 GiB GPU KV、24,576 token 批次预算和 8,192 token 长预填充阈值。D 使用 8,192 token 批次预算、自定义 all-reduce 和已测 TP4 FP8 MoE 表。KV 交接使用 NIXL/UCX。[64 用户报告](../../../../reports/glm-5.3-flash-kcoder-c64-20261205.md)

| 实测组 | P、D 引擎选项 | 代理选项 | KCoder 构建 |
|---|---|---|---|
| `pure` | `--kcoder-c64` | `--kcoder-c64` | `2.0.63-b867e8520` |
| `overflow` | `--kcoder-c64` | `--kcoder-c64 --decode-overflow` | `2.0.63-c6c879e77` |
| `overflow-cpu` | `--kcoder-c64 --cpu-kv-offload` | `--kcoder-c64 --decode-overflow` | `2.0.63-c6c879e77` |

第三组 P、D 各有 64 GiB CPU KV，四个 rank 平均分配，使用 lazy 模式。溢出组在 D 连续两个采样达到 60 条运行请求或 KV 使用率达到 90% 时，可以让 P 承接最多 8 条本地解码。D 的 KV 退出阈值为 85%。P 的准入仍使用常规预填充排队和 KV 预算检查。

## 部署

设置 `GLM_MODEL_DIR` 为本地 GLM-5.3-Flash 权重目录。启动器使用已存在的固定 vLLM 0.34.0 ROCm 容器镜像。执行前可加 `--dry-run` 查看命令。下面是双端 CPU 卸载组的启动示例。

```sh
launcher=scripts/flash-pd/glm/launch.sh
bash "$launcher" --kcoder-c64 --cpu-kv-offload prefill
bash "$launcher" --kcoder-c64 --cpu-kv-offload decode
bash "$launcher" --kcoder-c64 --decode-overflow proxy
```

默认代理、P、D 的 HTTP 端口分别为 32250、32251、32252。可用 `GLM_PROXY_PORT`、`GLM_P_PORT`、`GLM_D_PORT` 统一覆盖。若要热调策略，先将 [config.json](policy/config.json) 复制到可写目录，再为代理启动指定 `GLM_PD_OVERFLOW_POLICY_DIR`。运行中在该目录内原子替换 `config.json`，通过代理 `/health` 查验已加载的策略和修订号。实测组在启动客户端前核对仓库记录的 D60 策略。

## 启动原始工作负载

三组使用同一份 64 任务、874 轮计划的 `research-kcoder-c64` 包。任务包与 `run-kcoder-research.py` 及其采样、容器辅助脚本保存在本机压测工作区 `/data/nvme0/weights/scripts/2026/12/04/glm-opencode-mi300x/`。在其他主机上复跑时，需要提供同一份任务包和兼容的 KCoder 研究 runner。包装脚本按 [client.json](client.json) 核验任务清单、二进制 SHA-256、并发、P/D CPU KV 配置和代理策略。

```sh
runner="$RESEARCH_WORKSPACE/run-kcoder-research.py"
package="$RESEARCH_WORKSPACE/research-kcoder-c64"
arm=overflow-cpu
run=scripts/flash-pd/glm/kcoder-c64/run.sh
bash "$run" --plan "$arm" "$runner" "$package" "$KCODER_BINARY" "$OUT"
bash "$run" "$arm" "$runner" "$package" "$KCODER_BINARY" "$OUT"
```

两轮溢出测试启用会话路由亲和。每轮都从 64 个新会话开始，请求的本地输出限制为 8,192，发送给引擎的输出上限为 40,960。压测过程可另外运行本机的 `sample-agent-engines.py`，将结果写入 `"$OUT-runtime.jsonl"`。采样命令如下。

```sh
python3 -B "$RESEARCH_WORKSPACE/sample-agent-engines.py" \
    --proxy-port "${GLM_PROXY_PORT:-32250}" "${GLM_P_PORT:-32251}" "${GLM_D_PORT:-32252}" \
    > "$OUT-runtime.jsonl"
```

报告检查点取第 32 位用户达到 64、120、124 Ki token 的成功请求。三轮实测使用各自的人工停测时刻，复现统计时使用同一关停边界截断请求和采样。双端卸载组另有 128 Ki 检查点。
