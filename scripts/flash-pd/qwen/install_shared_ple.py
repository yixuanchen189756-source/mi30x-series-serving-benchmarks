"""Emit the AMD Qwen PLE layer for the pinned vLLM image with an opt-in hook."""

from hashlib import sha256
from pathlib import Path
import sys


PACKAGE = Path("/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp")
LAYER = PACKAGE / "amd/ple_layer.py"
COMMON = PACKAGE / "common/ngram_embedding.py"
LAYER_SHA = "7a5968fe2719eb6f9d764dfc7a23caa70cb7a26e637b3d2fa007a80bbec8921f"
COMMON_SHA = "0b06fffed140b15c60ee7faf3078dc839270e807942e753a14af917978f017b8"

HOOK = "        self.ngram_embedding = embedding_cls(\n"
IMPORT = "\nimport torch\n"
SELECT_SHARED = """        if os.environ.get("VLLM_QWEN_PLE_SHARED_DIR"):
            if engram_config is None or not engram_config.cpu_offload:
                raise ValueError("Shared Qwen PLE requires Engram CPU offload.")
            from .shared_ple import Qwen4ExpPLESharedHostEmbedding

            embedding_cls = Qwen4ExpPLESharedHostEmbedding
"""


def render(layer: bytes, common: bytes) -> str:
    if sha256(layer).hexdigest() != LAYER_SHA or sha256(common).hexdigest() != COMMON_SHA:
        raise ValueError("Qwen PLE files do not match the pinned vLLM image.")
    source = layer.decode()
    if source.count(HOOK) != 1 or source.count(IMPORT) != 1:
        raise ValueError("Expected exactly one AMD PLE embedding construction and torch import.")
    source = source.replace(IMPORT, "\nimport os\n\nimport torch\n")
    source = source.replace(HOOK, SELECT_SHARED + HOOK)
    compile(source, str(LAYER), "exec")
    return source


if __name__ == "__main__":
    sys.stdout.write(render(LAYER.read_bytes(), COMMON.read_bytes()))
