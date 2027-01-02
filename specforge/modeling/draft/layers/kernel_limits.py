"""Shape limits of the Triton kernels, importable without Triton."""

MIN_FUSED_HEAD_DIM = 16
MAX_FUSED_HEAD_DIM = 256
MAX_NORM_HIDDEN = 16384
MAX_NORM_HIDDEN_NPU = 8192
MAX_BLOCK_MERGE_SIZE = 32


def rmsnorm_backward_options(device_type: str, block_size: int) -> dict:
    """Wide Ascend reductions need a single buffer to fit in Unified Buffer."""
    if device_type == "npu" and block_size > 4096:
        return {"multibuffer": False}
    return {}


def next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length() if value > 1 else 1


def _is_fused_head_dim(head_dim: int) -> bool:
    return (
        MIN_FUSED_HEAD_DIM <= head_dim <= MAX_FUSED_HEAD_DIM
        and (head_dim & (head_dim - 1)) == 0
    )


def supports_fused_qknorm_rope_dim(head_dim: int) -> bool:
    """Return whether ``head_dim`` is a supported power-of-two width."""
    return _is_fused_head_dim(head_dim)


def supports_block_merge(*, head_dim: int, value_head_dim: int) -> bool:
    """Whether the block-merge kernel tiles these query/key and value head widths."""
    return head_dim == value_head_dim and _is_fused_head_dim(head_dim)
