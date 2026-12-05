"""Attach one ROCm DeepSeek Engram TP shard to checkpoint-backed shared pages."""

import mmap
import os
from pathlib import Path
import weakref

import numpy as np
import torch

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.cpu.host_register import host_register, host_unregister

from ..common.engram import EngramLayout, ParallelEngramEmbedding
from .engram_shared_cache import load_cache, table_identity


logger = init_logger(__name__)


def _unregister(mapping: mmap.mmap, address: int) -> None:
    # The finalizer retains the mapping until HIP has released registration.
    host_unregister(address)


def _map_shard(
    cache_dir: Path,
    table: dict,
    row_start: int,
    row_end: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    columns = table["shape"][1]
    # Both the FP8 matrix and E8M0 exponents store one byte per value.
    byte_start = row_start * columns
    byte_count = (row_end - row_start) * columns
    map_offset = byte_start - byte_start % mmap.ALLOCATIONGRANULARITY
    local_offset = byte_start - map_offset
    map_size = local_offset + byte_count
    path = cache_dir / table["filename"]

    # ROCm host registration needs a writable mapping. Model loading leaves the
    # checkpoint bytes intact, and the runtime only reads from the shared pages.
    with path.open("r+b") as backing:
        info = os.fstat(backing.fileno())
        if table_identity(info) != table["identity"]:
            raise ValueError(f"The shared Engram backing file changed before mapping: {path}")
        mapping = mmap.mmap(
            backing.fileno(), map_size, access=mmap.ACCESS_WRITE, offset=map_offset
        )

    owner = np.frombuffer(mapping, dtype=np.uint8)
    address = int(owner.ctypes.data)
    if not host_register(address, map_size):
        del owner
        mapping.close()
        raise RuntimeError(f"HIP could not register the shared Engram mapping: {path}")
    finalizer = weakref.finalize(owner, _unregister, mapping, address)
    finalizer.atexit = False

    data = torch.from_numpy(owner)[local_offset : local_offset + byte_count]
    weight = data.view(dtype).view(row_end - row_start, columns)
    if not weight.is_pinned():
        raise RuntimeError(f"PyTorch did not recognize the shared Engram pages: {path}")

    logger.info(
        "Mapped shared DeepSeek Engram %s dev=%s inode=%s rows [%d, %d), bytes=%d",
        table["tensor_name"],
        info.st_dev,
        info.st_ino,
        row_start,
        row_end,
        byte_count,
    )
    return weight


class SharedEngramEmbedding(ParallelEngramEmbedding):
    def __init__(
        self,
        layout: EngramLayout,
        layer_hash_index: int,
        cache_dir: Path,
        tables: dict,
    ) -> None:
        self._cache_dir = cache_dir
        self._tables = tables
        self._weight_loader = self._validate_checkpoint_weight
        super().__init__(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            cpu_offload=True,
        )

    def _allocate_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        start, end = self.vocab_start_idx, self.vocab_end_idx
        weight = self._tables["weight"]
        scale = self._tables["scale"]
        if (
            self.dp_size != 1
            or self.peer_rows
            or torch.get_default_device().type == "meta"
            or not 0 <= start < end <= self.num_embeddings
            or weight["dtype"] != "F8_E4M3"
            or weight["shape"] != [self.num_embeddings, self.dim]
            or scale["dtype"] != "F8_E8M0"
            or scale["shape"] != [self.num_embeddings, self.dim // self.block_size]
        ):
            raise ValueError("The shared Engram table does not match the engine's TP layout.")

        return (
            _map_shard(self._cache_dir, weight, start, end, torch.float8_e4m3fn),
            _map_shard(self._cache_dir, scale, start, end, torch.uint8),
        )

    def _validate_checkpoint_weight(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        if param is self.weight:
            table = self._tables["weight"]
            dtypes = (torch.float8_e4m3fn,)
        elif param is self.weight_scale_inv:
            table = self._tables["scale"]
            dtypes = (torch.float8_e8m0fnu, torch.uint8)
        else:
            raise ValueError("An unexpected parameter targeted the shared Engram table.")

        # The builder copied the checkpoint bytes, including the raw E8M0
        # exponents for the uint8 scale parameter. Keep the existing mapper and
        # parameter accounting without copying into the shared mappings.
        if list(loaded_weight.shape) != table["shape"] or loaded_weight.dtype not in dtypes:
            raise ValueError(f"Unexpected tensor for shared Engram {table['tensor_name']}.")


def create_shared_embedding(
    layout: EngramLayout, layer_hash_index: int, cache_dir: str
) -> SharedEngramEmbedding:
    config = get_current_vllm_config()
    engram = config.engram_config
    if (
        not current_platform.is_rocm()
        or engram is None
        or not engram.cpu_offload
        or engram.dp_shared_memory
        or config.parallel_config.data_parallel_size != 1
    ):
        raise ValueError("Shared DeepSeek Engram requires ROCm, CPU offload and DP=1.")
    if config.load_config.load_format == "dummy":
        raise ValueError("Shared DeepSeek Engram requires loading the actual checkpoint.")

    directory = Path(cache_dir)
    manifest = load_cache(directory, Path(config.model_config.model))
    layer_id = str(layout.layer_ids[layer_hash_index])
    return SharedEngramEmbedding(layout, layer_hash_index, directory, manifest["tables"][layer_id])
