"""Warm the bundled AITER INT4 implementation through its public API."""

from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path


def main():
    path = Path(distribution("vllm").locate_file(
        "vllm/distributed/device_communicators/quick_all_reduce.py"
    ))
    aiter = Path(distribution("amd-aiter").locate_file(
        "aiter/ops/flydsl/quick_allreduce_int4.py"
    ))
    original = path.read_bytes()
    if sha256(original).hexdigest() != "cd5d38aaff6f2504041028675e87dd2ab58241ab5ead839df5568076ea20486f":
        raise ValueError(f"Unexpected vLLM QuickReduce source at {path}")
    if sha256(aiter.read_bytes()).hexdigest() != "cc41554f127eb6128f7a94bd69c6f8e76414bbffd73bc8f5054f67f5384407a8":
        raise ValueError(f"Unexpected AITER QuickReduce implementation at {aiter}")
    old = (
        b"        warmup = torch.empty(MB, dtype=torch.bfloat16, device=self.device)\n"
        b"        flydsl_int4.compile(warmup, torch.empty_like(warmup))"
    )
    new = (
        b"        warmup = torch.zeros(MB, dtype=torch.bfloat16, device=self.device)\n"
        b"        warmup_out = torch.empty_like(warmup)\n"
        b"        compile_warmup = getattr(flydsl_int4, 'compile', None)\n"
        b"        if compile_warmup is None:\n"
        b"            flydsl_int4.allreduce(warmup, warmup_out)\n"
        b"        else:\n"
        b"            compile_warmup(warmup, warmup_out)"
    )
    if original.count(old) != 1:
        raise ValueError("Expected one FlyDSL INT4 warmup site")
    patched = original.replace(old, new)
    compile(patched, str(path), "exec")
    path.write_bytes(patched)
    print("Installed the AITER INT4 QuickReduce warmup compatibility change")


if __name__ == "__main__":
    main()
