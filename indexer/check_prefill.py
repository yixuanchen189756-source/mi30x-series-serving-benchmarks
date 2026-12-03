"""对比同一批 FP4 网格 Q/K 的 BF16 评分和 MI300X FP8 评分。"""

import torch

from sglang.kernels.ops.attention.dsv4.torch_quant import fake_quant_fp4
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer

torch.manual_seed(42)
q = fake_quant_fp4(torch.randn((32, 32, 128), device="cuda", dtype=torch.bfloat16))
k = fake_quant_fp4(torch.randn((65536, 128), device="cuda", dtype=torch.bfloat16))
weights = torch.rand((32, 32), device="cuda", dtype=torch.bfloat16)
results = []
for reference in (True, False):
    envs.SGLANG_DSV41_TORCH_PREFILL_INDEXER.set(reference)
    for _ in range(5):
        scores = DeepseekV41Indexer.scores(None, q, k, weights)
    assert torch.isfinite(scores).all()
    results.append(scores.topk(512, dim=-1).indices)
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(30):
        DeepseekV41Indexer.scores(None, q, k, weights)
    end.record()
    end.synchronize()
    print(f"SCORER: BF16 reference={reference}, rows=32, heads=32, context=65536, ms={begin.elapsed_time(end)/30:.4f}", flush=True)
overlap = (results[0][:, :, None] == results[1][:, None, :]).any(-1).float().mean().item()
assert overlap >= 0.97, overlap
print(f"PASS: FP8 score finite, top-512 overlap={overlap:.6f}, device={torch.cuda.get_device_name()}", flush=True)
for width in (1, 15, 17, 1023):
    envs.SGLANG_DSV41_TORCH_PREFILL_INDEXER.set(True)
    expected = DeepseekV41Indexer.scores(None, q[:1], k[:width], weights[:1])
    envs.SGLANG_DSV41_TORCH_PREFILL_INDEXER.set(False)
    actual = DeepseekV41Indexer.scores(None, q[:1], k[:width], weights[:1])
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.1)
print("PASS: FP8 scorer unaligned short contexts 1/15/17/1023", flush=True)
