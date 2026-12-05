"""Attach an immutable checkpoint PLE table to an AMD Qwen worker."""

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

from ..common.ngram_embedding import Qwen4ExpPLEPinnedHostEmbedding
from .ple_shared_cache import load_cache, table_identity


logger = init_logger(__name__)


def _unregister(mapping: mmap.mmap, pointer: int) -> None:
    # The finalizer owns the mmap until HIP has released the registration.
    host_unregister(pointer)


class Qwen4ExpPLESharedHostEmbedding(Qwen4ExpPLEPinnedHostEmbedding):
    """Look up the worker's TP shard without a private pinned table."""

    def __init__(self, *args, prefix: str, **kwargs):
        if not current_platform.is_rocm():
            raise RuntimeError("The Qwen shared PLE launcher requires ROCm.")
        self._shared_dir = Path(os.environ["VLLM_QWEN_PLE_SHARED_DIR"])
        model = get_current_vllm_config().model_config.model
        self._shared_manifest = load_cache(self._shared_dir, Path(model))
        checkpoint_name = self._shared_manifest["tensor_name"].removesuffix(".weight")
        # vLLM and the checkpoint use different outer prefixes for this layer.
        _, delimiter, layer_name = checkpoint_name.partition(".layers.")
        if not delimiter or not prefix.endswith(delimiter + layer_name):
            raise ValueError(f"The shared PLE table does not match layer {prefix}.")
        super().__init__(*args, prefix=prefix, **kwargs)

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        manifest = self._shared_manifest
        shard = self.shard_indices
        start, end = shard.org_vocab_start_index, shard.org_vocab_end_index
        if (
            manifest["dtype"] != "F8_E4M3"
            or dtype != torch.float8_e4m3fn
            or self.org_vocab_size != manifest["rows"]
            or embedding_dim != manifest["columns"]
            or not 0 <= start < end <= manifest["rows"]
            or end - start != num_embeddings
        ):
            raise ValueError("The shared PLE layout differs from the engine's quantized TP shard.")

        # F8_E4M3 has one byte per element. Map only the local vocabulary shard.
        byte_start = start * embedding_dim
        byte_count = num_embeddings * embedding_dim
        map_offset = byte_start - byte_start % mmap.ALLOCATIONGRANULARITY
        local_offset = byte_start - map_offset
        map_size = local_offset + byte_count
        with (self._shared_dir / "table.fp8").open("r+b") as backing:
            info = os.fstat(backing.fileno())
            if table_identity(info) != manifest["table"]:
                raise ValueError("The shared PLE backing file changed before mapping.")
            mapping = mmap.mmap(
                backing.fileno(), map_size, access=mmap.ACCESS_WRITE, offset=map_offset
            )

        # HIP registers the mapping per process. Allocation is file-backed
        # MAP_SHARED (ACCESS_WRITE), so the physical pages are held once.
        owner = np.frombuffer(mapping, dtype=np.uint8)
        address = int(owner.ctypes.data)
        if not host_register(address, map_size):
            del owner
            mapping.close()
            raise RuntimeError("HIP could not register the shared PLE mapping.")
        finalizer = weakref.finalize(owner, _unregister, mapping, address)
        finalizer.atexit = False
        data = torch.from_numpy(owner)[local_offset : local_offset + byte_count]
        weight = data.view(dtype).view(num_embeddings, embedding_dim)
        if not weight.is_pinned():
            # The UVA helper would otherwise allocate and copy a private table.
            raise RuntimeError("PyTorch did not recognize the shared PLE mapping as pinned.")
        logger.info(
            "Mapped shared Qwen PLE dev=%s inode=%s, rows [%d, %d), bytes=%d",
            info.st_dev, info.st_ino, start, end, byte_count,
        )
        return weight

    def weight_loader(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        checkpoint_start: int | None = None,
    ) -> None:
        if param is not self.weight:
            super().weight_loader(param, loaded_weight, checkpoint_start=checkpoint_start)
            return
        # The builder has already loaded the weight. Let the stock loader copy
        # the small scale and other parameters into their original storage.
        if (
            type(checkpoint_start) is not int
            or loaded_weight.ndim != 2
            or loaded_weight.dtype != self.weight.dtype
            or loaded_weight.shape[1] != self.embedding_dim
            or not 0 <= checkpoint_start <= checkpoint_start + loaded_weight.shape[0]
            <= self.org_vocab_size
        ):
            raise ValueError("An unexpected checkpoint tensor targeted the shared PLE weight.")
