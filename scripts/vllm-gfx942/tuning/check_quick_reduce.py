"""Check the bundled four-rank INT4 collective at prefill message sizes."""

import json
import os

import torch
import torch.distributed as dist

from aiter.ops.flydsl import QuickAllReduceInt4


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    collective = QuickAllReduceInt4(
        group=dist.group.WORLD, device=rank, rank=rank, world_size=dist.get_world_size()
    )
    try:
        for elements in (1024 * 1024, 8192 * 5120, 24576 * 5120):
            torch.manual_seed(1017 + rank)
            data = torch.randn(elements, dtype=torch.bfloat16, device=rank)
            response = torch.empty_like(data)
            collective.allreduce(data, response)
            torch.cuda.synchronize()

            reference = data[::16384].float().cpu()
            dist.all_reduce(reference)
            actual = response[::16384].float().cpu()
            error = (actual - reference).square().sum().item()
            signal = reference.square().sum().item()
            assert torch.isfinite(actual).all()
            assert error < 0.02 * signal, (rank, elements, error, signal)
            print(json.dumps({"rank": rank, "elements": elements,
                              "relative_squared_error": error / signal}), flush=True)
        dist.barrier()
    finally:
        collective.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
