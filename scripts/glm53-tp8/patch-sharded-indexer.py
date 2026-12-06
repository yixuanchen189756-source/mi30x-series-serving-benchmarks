import argparse
from pathlib import Path
import sysconfig


MODEL_PATH = "vllm/models/deepseek_v32/amd/rocm.py"
INDEXER_PATH = "vllm/v1/attention/ops/rocm_aiter_mla_sparse.py"

MODEL_MARKER = """        self.indexer_op: SparseAttnIndexer | None = None
        if self.indexer is not None:
"""
MODEL_MARKED = MODEL_MARKER + """            parallel_config = vllm_config.parallel_config
            self.indexer.k_cache.use_tp_sharded_prefill = (
                os.environ.get("VLLM_GLM53_TP_SHARDED_PREFILL_INDEXER") == "1"
                and vllm_config.model_config.hf_config.model_type == "glm_moe_dsa"
                and parallel_config.tensor_parallel_size == 8
                and parallel_config.pipeline_parallel_size == 1
                and parallel_config.data_parallel_size == 1
                and parallel_config.prefill_context_parallel_size == 1
                and parallel_config.decode_context_parallel_size == 1
                and parallel_config.nnodes == 1
                and not parallel_config.enable_expert_parallel
                and not parallel_config.use_ubatching
                and vllm_config.speculative_config is None
            )
"""

INDEXER_DEF = """@eager_break_during_capture
def rocm_aiter_sparse_attn_indexer(
"""
INDEXER_HELPERS = """def _tp_indexer_row_range(num_rows: int, rank: int, world_size: int):
    rows_per_rank = (num_rows + world_size - 1) // world_size
    start = min(rank * rows_per_rank, num_rows)
    return start, min(start + rows_per_rank, num_rows), rows_per_rank


def _gather_tp_indexer_rows(
    local_indices: torch.Tensor,
    full_indices: torch.Tensor,
    rows_per_rank: int,
    tp_group,
) -> None:
    # Request-relative indices fit signed int16. Carry pairs as int32 through
    # RCCL, then sign-extend on copy so the -1 sentinel survives.
    packed = local_indices.new_empty(
        (rows_per_rank, full_indices.shape[1]), dtype=torch.int16
    )
    local_rows = local_indices.shape[0]
    packed[:local_rows].copy_(local_indices)
    if local_rows < rows_per_rank:
        packed[local_rows:].fill_(-1)
    gathered = tp_group.all_gather(packed.view(torch.int32), dim=0)
    full_indices.copy_(gathered.view(torch.int16)[: full_indices.shape[0]])


"""

LOOP_MARKER = """        for chunk in prefill_metadata.chunks:
            k_fp8 = k_fp8_full[: chunk.total_seq_lens]
"""
LOOP_MARKED = """        tp_group = None
        cache_layer = forward_context.no_compile_layers.get(k_cache_prefix)
        if (
            _ON_GFX942
            and getattr(cache_layer, "use_tp_sharded_prefill", False)
            and forward_context.cudagraph_runtime_mode == CUDAGraphMode.NONE
            and prefill_metadata.shardq_gather_indices is None
            and skip_k_cache_insert
            and candidate_blocks is None
            and not candidate_write
            and compress_ratio == 1
            and topk_tokens == 2048
            and q_fp8.dtype == FP8_DTYPE
            and q_fp8.shape[1:] == (32, 128)
        ):
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
            if tp_group.world_size != 8:
                tp_group = None
""" + LOOP_MARKER

SCORE = """            logits = rocm_fp8_mqa_logits(
                q_fp8[chunk.token_start : chunk.token_end],
                (k_fp8, k_scale.view(torch.float32)),
                weights[chunk.token_start : chunk.token_end],
                chunk.cu_seqlen_ks,
                chunk.cu_seqlen_ke,
            )
"""
SHARDED_SCORE = """            chunk_rows = chunk.token_end - chunk.token_start
            token_slice = slice(chunk.token_start, chunk.token_end)
            row_starts = chunk.cu_seqlen_ks
            row_ends = chunk.cu_seqlen_ke
            rows_per_rank = None
            if (
                tp_group is not None
                and chunk_rows >= 2048
                and 4096 <= chunk.max_seqlen_k
                and chunk.total_seq_lens <= 32767
            ):
                start, end, rows_per_rank = _tp_indexer_row_range(
                    chunk_rows, tp_group.rank_in_group, tp_group.world_size
                )
                token_slice = slice(chunk.token_start + start, chunk.token_start + end)
                row_starts = row_starts[start:end]
                row_ends = row_ends[start:end]
            logits = rocm_fp8_mqa_logits(
                q_fp8[token_slice],
                (k_fp8, k_scale.view(torch.float32)),
                weights[token_slice],
                row_starts,
                row_ends,
            )
"""

TOPK = """            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]

            num_rows = logits.shape[0]

            if rocm_aiter_ops.is_indexer_top_k_supported(
                is_prefill=True,
                compress_ratio=compress_ratio,
                num_rows=num_rows,
                max_valid_seq_len=chunk.max_seqlen_k,
                topk_tokens=topk_tokens,
            ):
                _launch_aiter_top_k_per_row_prefill(
                    logits,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    topk_indices,
                    topk_tokens,
                )
            else:
                torch.ops._C.top_k_per_row_prefill(
                    logits,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    topk_indices,
                    num_rows,
                    logits.stride(0),
                    logits.stride(1),
                    topk_tokens,
                )
"""
SHARDED_TOPK = """            topk_indices = topk_indices_buffer[token_slice, :topk_tokens]

            if rocm_aiter_ops.is_indexer_top_k_supported(
                is_prefill=True,
                compress_ratio=compress_ratio,
                num_rows=chunk_rows,
                max_valid_seq_len=chunk.max_seqlen_k,
                topk_tokens=topk_tokens,
            ):
                _launch_aiter_top_k_per_row_prefill(
                    logits,
                    row_starts,
                    row_ends,
                    topk_indices,
                    topk_tokens,
                )
            else:
                torch.ops._C.top_k_per_row_prefill(
                    logits,
                    row_starts,
                    row_ends,
                    topk_indices,
                    logits.shape[0],
                    logits.stride(0),
                    logits.stride(1),
                    topk_tokens,
                )
            if rows_per_rank is not None:
                full_indices = topk_indices_buffer[
                    chunk.token_start : chunk.token_end, :topk_tokens
                ]
                _gather_tp_indexer_rows(
                    topk_indices, full_indices, rows_per_rank, tp_group
                )
                if tp_group.rank_in_group == 0:
                    logger.info_once("GLM-5.3 TP8 sharded prefill indexer active")
                    if (
                        chunk_rows in (8192, 8197)
                        and chunk.total_seq_lens == chunk_rows
                        and layer_attn_metadata.num_prefills == 1
                    ):
                        logger.info_once(
                            "GLM-5.3 TP8 sharded prefill probe rows=%d keys=%d",
                            chunk_rows,
                            chunk.total_seq_lens,
                        )
"""

PATCHES = {
    MODEL_PATH: [
        ("from typing import cast\n", "import os\nfrom typing import cast\n"),
        (MODEL_MARKER, MODEL_MARKED),
    ],
    INDEXER_PATH: [
        (INDEXER_DEF, INDEXER_HELPERS + INDEXER_DEF),
        (LOOP_MARKER, LOOP_MARKED),
        (SCORE, SHARDED_SCORE),
        (TOPK, SHARDED_TOPK),
    ],
}


def patched_source(path: Path, replacements):
    source = path.read_text()
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"Expected exactly one match for {old.splitlines()[0]!r} in {path}")
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(sysconfig.get_path("purelib")))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    updated = {
        args.source / name: patched_source(args.source / name, replacements)
        for name, replacements in PATCHES.items()
    }
    for path, source in updated.items():
        if not args.check:
            path.write_text(source)
        print(f"{'Validated' if args.check else 'Patched'} {path}")


if __name__ == "__main__":
    main()
