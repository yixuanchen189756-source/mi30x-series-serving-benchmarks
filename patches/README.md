# 补丁来源与校验

| 材料 | 实测基线 | 变更及核验 |
|---|---|---|
| [sglang-gfx942.patch](sglang-gfx942.patch) | SGLang `b07c70112c175eb7ca3c157c7bbc7847cc398d7d` | 原测试使用的本地 MI300X 移植，共 13 个 Python 文件。覆盖权重缩放与 MoE、gfx942 候选块与稀疏注意力、HIP 索引计分、缓存布局和模型参数解析。保留同一工作树中的 A16W4 分支，本文两组 FP8 配置选择 Triton。 |
| [sglang-patched.sha256](sglang-patched.sha256) | 上述移植应用后的测试工作树 | `prepare-sglang.sh` 逐文件验证。另从固定提交归档实际重建并比较，`python/sglang` 下 4,410 个 Python 文件的名称与内容全部匹配实测目录。 |
| [mooncake-hip-offset.patch](mooncake-hip-offset.patch) | Mooncake `78566d459c140956fd15606e102132b1acc83eec` | 实测使用的六个 C++ 文件，移植自上游 PR #3548。HIP IPC 在共享底层显存分配时携带子区域偏移；按传输类型注销对应注册信息。为较早分支适配了 TransferMetadata 接口、删除条件及 RDMA 调用。上游的 Python 回归测试可在 PR 查阅。 |

SGLang 补丁 SHA-256 为 `f67316f333a295bba8d7675120fe5d27c4296e98f54f04df761bc6f8558a9de5`。Mooncake 补丁 SHA-256 为 `b1a34f7b03a00b94107978335a09c8b959958f0fc4be4f248bd83d2e835d9b0b`。历史实测使用的 Mooncake CPython 3.12 扩展 SHA-256 为 `db4d46cd71432cb8d6d1df203141b82671869a8d1fbde5ee2683882e75aa4f10`。本地重新链接后的二进制哈希可受工具链、构建路径和构建元数据影响。

上游 SGLang 与 Mooncake 均提供 Apache License 2.0。随附各自的原始许可证，并用上述表格标明本地改动与上游移植来源。源码获取、构建及服务端运行为独立步骤。[SGLang 基线提交](https://github.com/sgl-project/sglang/commit/b07c70112c175eb7ca3c157c7bbc7847cc398d7d) · [Mooncake 上游修复及贡献者](https://github.com/kvcache-ai/Mooncake/pull/3548) · [Mooncake 合并提交](https://github.com/kvcache-ai/Mooncake/commit/748af1a53dba2d57c110de0e7feb5613ddb8835b) · [SGLang 许可证](LICENSE-SGLang) · [Mooncake 许可证](LICENSE-Mooncake) · [服务端说明](../scripts/SERVING.md)
