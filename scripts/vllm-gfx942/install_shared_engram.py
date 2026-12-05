"""Emit the pinned AMD DeepSeek Engram module with an opt-in host-table hook."""

from hashlib import sha256
from pathlib import Path
import sys


PACKAGE = Path("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v41")
AMD_ENGRAM = PACKAGE / "amd/engram.py"
COMMON_ENGRAM = PACKAGE / "common/engram.py"
AMD_SHA = "6a458dd68626126142fbf7f7deba5cdc2f66bc6489feee511fe903eca9bcdecc"
COMMON_SHA = "9a35baf05fd869e9f757ff88a541101d42612ed90f01cf08cb3d0a6b09c6a270"

IMPORT = "\nimport torch\n"
HOOK = "    kv_shards: int = 1\n"
SHARED_EMBEDDING = """
    def _create_embedding(self, layout, layer_hash_index):
        cache_dir = os.environ.get("VLLM_DSV41_ENGRAM_SHARED_DIR")
        if not cache_dir:
            return super()._create_embedding(layout, layer_hash_index)

        from .shared_engram import create_shared_embedding

        return create_shared_embedding(layout, layer_hash_index, cache_dir)
"""


def render(amd_source: bytes, common_source: bytes) -> str:
    if (
        sha256(amd_source).hexdigest() != AMD_SHA
        or sha256(common_source).hexdigest() != COMMON_SHA
    ):
        raise ValueError("DeepSeek Engram files do not match the pinned AMD vLLM image.")

    source = amd_source.decode()
    if source.count(IMPORT) != 1 or source.count(HOOK) != 1:
        raise ValueError("Could not locate the AMD Engram class in the pinned vLLM image.")
    source = source.replace(IMPORT, "\nimport os\n\nimport torch\n")
    source = source.replace(HOOK, HOOK + SHARED_EMBEDDING)
    compile(source, str(AMD_ENGRAM), "exec")
    return source


if __name__ == "__main__":
    sys.stdout.write(render(AMD_ENGRAM.read_bytes(), COMMON_ENGRAM.read_bytes()))
