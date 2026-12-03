"""Local DeepSeek-V4.1 gfx942 routed-expert loader for vLLM 0.34.0.

Checkpoint staging keeps vLLM's original TP-aware MXFP4 loaders. The final
parameters and forward kernel use vLLM's normal dynamic W8A8 Triton path.
"""
import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.platforms import current_platform

from .convert_rocm import convert_mxfp4_to_block_fp8_rocm

logger = init_logger(__name__)
BLOCK = 64


class DeepseekV41ConvertedFp8MoE(Fp8MoEMethod):
    supports_pre_processed_weights = False

    def __init__(self, layer, prefix):
        if not current_platform.is_rocm() or not current_platform.is_fp8_fnuz():
            raise ValueError("The local MXFP4-to-FP8 loader requires a ROCm FNUZ device.")
        if layer.moe_config.tp_size != 4 or layer.moe_config.ep_size != 1:
            raise ValueError("The local 1017 serving profile requires TP4/EP1.")
        self.prefix = prefix
        # RoutedExperts owns this config. The top-level VllmConfig and the
        # separate shared-expert MLP keep their original runtime choices.
        layer.moe_config.moe_backend = "triton"
        config = Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="dynamic",
                           weight_block_size=[BLOCK, BLOCK])
        super().__init__(config, layer)
        if self.fp8_backend != Fp8MoeBackend.TRITON or self.moe_block_shape != [BLOCK, BLOCK]:
            raise RuntimeError(f"Unexpected FP8 kernel selection: {self.fp8_backend}, {self.moe_block_shape}")

    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **extra_weight_attrs):
        if hidden_size % BLOCK or intermediate_size_per_partition % BLOCK:
            raise ValueError("Each gate, up and down TP projection must align to a 64-wide block.")
        if self.moe.w13_num_shards != 2 or self.moe.has_bias:
            raise ValueError("The 1017 routed expert loader requires bias-free gate/up/down weights.")
        if layer.expert_map_manager.num_fused_shared_experts:
            raise ValueError("Use VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 for this routed-only profile.")
        # Preserve checkpoint parameter names, packed shapes, E8M0 scale
        # decoding and the stock expert/TP sharding logic during staging.
        Mxfp4MoEMethod.create_weights(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition,
            params_dtype, **extra_weight_attrs)
        layer.orig_dtype = params_dtype
        layer.w13_input_scale = None
        layer.w2_input_scale = None

    @torch.no_grad()
    def process_weights_after_loading(self, layer):
        if layer.w13_weight.dtype == torch.float8_e4m3fnuz and self.moe_kernel is not None:
            return
        if layer.w13_weight.dtype != torch.uint8 or layer.w2_weight.dtype != torch.uint8:
            raise ValueError("Expected unshuffled MXFP4 bytes before conversion.")
        if layer.swiglu_limit != 10.0:
            raise ValueError(f"Unexpected DeepSeek-V4.1 expert activation bound {layer.swiglu_limit}.")
        # All 1017 TP4 gate/up boundaries are multiples of BLOCK, so the
        # fused w13 output never shares a scale between gate and up.
        w13, s13 = self._convert(layer.w13_weight, layer.w13_weight_scale)
        w2, s2 = self._convert(layer.w2_weight, layer.w2_weight_scale)
        layer.weight_block_size = [BLOCK, BLOCK]
        # Conversion already produced canonical gfx942 FNUZ + FP32 scales.
        # vLLM's serialized-FN normalization would double these scales again.
        self._setup_kernel(layer, w13, w2, s13, s2, None, None)
        del layer.w13_weight_scale
        del layer.w2_weight_scale
        logger.info("Converted 1017 routed MoE %s to %s; experts=%d, w13=%s w2=%s, "
                    "block=%s, runtime=%s, clamp=%s", self.prefix,
                    layer.w13_weight.dtype, self.num_experts,
                    tuple(layer.w13_weight.shape), tuple(layer.w2_weight.shape),
                    layer.weight_block_size, self.experts_cls.__name__, layer.swiglu_limit)

    @staticmethod
    def _convert(weight, source_scale):
        e, n, packed_k = weight.shape
        k = packed_k * 2
        if source_scale.dtype != torch.uint8 or source_scale.shape != (e, n, k // 32):
            raise ValueError("Expected raw checkpoint E8M0 bytes for each group of 32 weights.")
        quantized, scale = convert_mxfp4_to_block_fp8_rocm(weight, source_scale, block_size=BLOCK)
        if quantized.dtype != torch.float8_e4m3fnuz or quantized.shape != (e, n, k):
            raise ValueError("Converted weights did not match the gfx942 Triton expert layout.")
        if scale.dtype != torch.float32 or scale.shape != (e, n // BLOCK, k // BLOCK):
            raise ValueError("Converted scales did not match the 64x64 Triton expert grid.")
        return quantized, scale
