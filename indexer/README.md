# 索引器打分

两种服务布局都启用 MI300X 的 FP8 预填充打分。下列数据来自独立内核实验，服务吞吐使用整批 SGLang 客户端计时。

| MI300X 预填充打分，32 行、32 个头、65,536 个 K 位置 | 平均耗时 |
|---|---:|
| BF16 参考实现 | 0.2837 ms |
| FP8 打分 | 0.2038 ms |

输入是种子 42 的 FP4 网格 Q/K。两条路径在该样本上的 top-512 集合重合率为 100%。在已准备的 SGLang GPU 环境中执行 `python3 indexer/check_prefill.py` 可复测。原始计时保存在 [prefill-validation.txt](prefill-validation.txt)。

解码端使用 paged 索引打分与 BF16 K 复用。另对固定版本的 Triton 进行了 gfx942 离线编译，覆盖普通分页、分组、候选掩码和 BF16 修复。被称为 FP8 的现有分支在这些配置下生成了 FP16 MFMA 指令，常规分支生成 BF16 MFMA。该检查只观测编译产物，实际解码耗时与数值误差需要 GPU 测试。[编译结果](decode-isa.json)

```bash
# SGLANG_SRC 指向打过 gfx942 补丁的源码树，SERVING_IMAGE 可覆盖默认的本机镜像 ID。
./indexer/check_decode_isa.sh > reproduced-isa.json
```
