"""Install the opt-in DeepSeek-V4.1 routed-expert branch into the pinned build root."""
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
import shutil


def main():
    root = Path(distribution("vllm").locate_file("vllm/models/deepseek_v41"))
    path = root / "quant_config.py"
    original = path.read_bytes()
    if sha256(original).hexdigest() != "8eae36facb69610005d26b67d9583790d9a0a99ce565c820d1da700da9fb3bee":
        raise ValueError(f"Expected the original v0.34.0 DeepSeek quant config: {path}")
    anchor = b"                return Mxfp4MoEMethod(layer.moe_config, activation_key=kMxfp8Dynamic)"
    if original.count(anchor) != 1:
        raise ValueError("Routed expert dispatch site is ambiguous")
    local = Path(__file__).resolve().parent
    for filename in ("fp8_moe_integration.py", "convert_rocm.py", "convert_mxfp4.py"):
        shutil.copyfile(local / filename, root / filename)
    addition = (
        b'                import os\n'
        b'                if os.environ.get("PD_EXPERT_FP8") == "1":\n'
        b'                    from .fp8_moe_integration import DeepseekV41ConvertedFp8MoE\n'
        b'                    return DeepseekV41ConvertedFp8MoE(layer, prefix)\n'
    )
    path.write_bytes(original.replace(anchor, addition + anchor))
    print(f"Installed opt-in routed-expert loader into {root}")


if __name__ == "__main__":
    main()
