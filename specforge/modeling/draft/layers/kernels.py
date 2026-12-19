"""Optional Liger RMSNorm/SwiGLU, Triton kernels, and the routed-expert kernel.

None of them changes checkpoint parameters.
"""

import logging

LIGER_REQUIREMENT = "liger-kernel>=0.8.3,<0.9"

import torch

from .attention.gqa import GQAAttention
from .conv.grouped_causal import GroupedCausalConv
from .decoder import DecoderLayer
from .kernel_limits import MAX_NORM_HIDDEN, supports_fused_qknorm_rope_dim
from .mlp.dense import DenseFFN
from .mlp.moe import MoEFFN, SharedExpert
from .norm.rms import RMSNorm
from .residual import StandardResidualConnection

_MAX_NORM_HIDDEN_NPU = 8192


def _uses_swiglu(module) -> bool:
    return isinstance(module, DenseFFN) or (
        isinstance(module, SharedExpert) and module.config.gated
    )


def liger_hidden_act(model):
    """Activation required by Liger SwiGLU, or None when no module uses SwiGLU."""
    activations = sorted(
        {m.config.hidden_act for m in model.modules() if _uses_swiglu(m)}
    )
    unsupported = [name for name in activations if name not in ("silu", "swish")]
    return unsupported[0] if unsupported else (activations or [None])[0]


def load_liger_kernels():
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction

    return LigerRMSNormFunction.apply, LigerSiLUMulFunction.apply


def fused_conv_unsupported(convolutions):
    """Why the Triton grouped convolution cannot run on these modules, or None."""
    for module in convolutions:
        if not module.base_kernel.is_cuda or module.base_kernel.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            return "requires CUDA/ROCm FP16/BF16/FP32 weights"
    try:
        from .conv.triton import supports_group_size
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] != "triton":
            raise
        return "requires Triton"
    if not all(supports_group_size(m.config.group_size) for m in convolutions):
        return "requires a power-of-two group_size <= 1024"
    return None


def _triton_unavailable():
    """Why the Triton kernels cannot be imported, or None."""
    try:
        from .kernels_triton import fused_rmsnorm  # noqa: F401
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] != "triton":
            raise
        return "requires Triton"
    return None


def fused_qknorm_rope_unsupported(attentions):
    """Why Triton fused QK-Norm+RoPE cannot run on these attention modules, or None."""
    for module in attentions:
        for norm in (module.q_norm, module.k_norm):
            if norm.weight.device.type not in (
                "cuda",
                "npu",
            ) or norm.weight.dtype not in (
                torch.float16,
                torch.bfloat16,
            ):
                return "requires CUDA/ROCm/Ascend NPU FP16/BF16 weights"
    if not all(supports_fused_qknorm_rope_dim(m.config.head_dim) for m in attentions):
        return "requires a power-of-two head_dim in [16, 256]"
    return _triton_unavailable()


def fused_qknorm_rope_enabled(model) -> bool:
    """Return whether any attention module in ``model`` uses fused QK-Norm+RoPE."""
    return any(
        isinstance(module, GQAAttention) and module.use_fused_qknorm_rope
        for module in model.modules()
    )


def configure_kernels(
    model,
    *,
    use_liger=False,
    use_fused_conv=None,
    use_fused_qknorm_rope=None,
    use_fused_rmsnorm=False,
):
    """Select the optional kernels of a built draft.

    MoE layers always run F.grouped_mm; every one is probed here, so widths it
    rejects (not multiples of 8 for bf16/fp16, 4 for fp32) fail at startup
    rather than fall back.

    Args:
        use_liger: Resolved Liger choice; True fails where Liger cannot run.
        use_fused_conv: True requires the Triton grouped convolution and fails
            where it cannot run; None uses it when the draft has grouped
            convolutions that all support it; False keeps the eager one.
        use_fused_qknorm_rope: True requires the Triton fused QK-Norm+RoPE
            kernel and fails where it cannot run; None uses it on every
            CUDA/ROCm FP16/BF16 head-scoped pre-RoPE RMSNorm attention when all
            of them support it; False keeps the eager path.
        use_fused_rmsnorm: Use Triton for weighted RMSNorm and the fused
            residual add, independently of Liger's SwiGLU.

    Returns:
        Whether the grouped convolutions use the Triton kernel.
    """
    convolutions = [m for m in model.modules() if isinstance(m, GroupedCausalConv)]
    if use_fused_conv is True and not convolutions:
        raise ValueError("use_fused_conv requires a grouped convolution")
    reason = (
        fused_conv_unsupported(convolutions)
        if convolutions and use_fused_conv is not False
        else None
    )
    if use_fused_conv is True and reason:
        raise ValueError(f"use_fused_conv {reason}")
    fused_conv = bool(convolutions) and use_fused_conv is not False and reason is None
    for module in convolutions:
        module.use_fused = fused_conv
    if convolutions:
        logging.getLogger(__name__).info(
            "Grouped convolution uses %s%s",
            "Triton" if fused_conv else "eager",
            f" (auto: {reason})" if reason and use_fused_conv is None else "",
        )
    for module in model.modules():
        if not isinstance(module, MoEFFN):
            continue
        try:
            module.experts.probe()
        except RuntimeError as error:
            weight = module.experts.gate_up_proj
            raise ValueError(
                f"F.grouped_mm cannot run a MoE layer (hidden_size {weight.shape[-1]}, "
                f"intermediate_size {module.config.experts.intermediate_size}, "
                f"{weight.dtype} on {weight.device.type}): {error}; hidden_size and "
                "intermediate_size must be multiples of 8 (bf16/fp16) or 4 (fp32)"
            ) from error

    fused_attentions = []
    if use_fused_qknorm_rope is not False:
        attentions = [
            m
            for m in model.modules()
            if isinstance(m, GQAAttention) and m.supports_fused_qknorm_rope_config()
        ]
        if use_fused_qknorm_rope and not attentions:
            raise ValueError(
                "use_fused_qknorm_rope requires head-scoped pre-RoPE RMSNorm attention"
            )
        reason = fused_qknorm_rope_unsupported(attentions) if attentions else None
        if use_fused_qknorm_rope and reason:
            raise ValueError(f"use_fused_qknorm_rope {reason}")
        if attentions:
            logging.getLogger(__name__).info(
                "QK-Norm+RoPE uses %s",
                f"eager (auto: {reason})" if reason else "Triton",
            )
        fused_attentions = [] if reason else attentions
    for module in model.modules():
        if isinstance(module, GQAAttention):
            module.use_fused_qknorm_rope = module in fused_attentions

    if use_fused_rmsnorm:
        weights = [
            m.weight
            for m in model.modules()
            if isinstance(m, RMSNorm) and m.weight is not None
        ]
        if not weights or any(
            w.device.type not in ("cuda", "npu")
            or w.dtype not in (torch.float16, torch.bfloat16)
            or w.numel()
            > (_MAX_NORM_HIDDEN_NPU if w.device.type == "npu" else MAX_NORM_HIDDEN)
            for w in weights
        ):
            max_width = (
                _MAX_NORM_HIDDEN_NPU
                if weights and any(w.device.type == "npu" for w in weights)
                else MAX_NORM_HIDDEN
            )
            raise ValueError(
                "use_fused_rmsnorm requires weighted CUDA/ROCm/Ascend NPU FP16/BF16 RMSNorm "
                f"with width <= {max_width}"
            )
        reason = _triton_unavailable()
        if reason:
            raise ValueError(f"use_fused_rmsnorm {reason}")
    rms_norm = swiglu = None
    if use_liger:
        if any(p.device.type != "cuda" for p in model.parameters()):
            raise ValueError("Liger kernels require a CUDA/ROCm model")
        rms_norm, swiglu = load_liger_kernels()

    logging.getLogger(__name__).info(
        "Weighted RMSNorm uses %s",
        "Triton" if use_fused_rmsnorm else "Liger" if use_liger else "PyTorch",
    )
    for module in model.modules():
        if isinstance(module, RMSNorm):
            module.liger_norm = rms_norm if module.weight is not None else None
            module.use_fused_triton = use_fused_rmsnorm and module.weight is not None
        elif isinstance(module, DecoderLayer):
            # The fused add replaces the standard residual sum feeding a
            # weighted post-attention RMSNorm.
            norm = module.post_attention_layernorm
            module.use_fused_add_rmsnorm = (
                use_fused_rmsnorm
                and isinstance(module.attention_connection, StandardResidualConnection)
                and isinstance(module.mlp_connection, StandardResidualConnection)
                and isinstance(norm, RMSNorm)
                and norm.weight is not None
            )
        elif _uses_swiglu(module) and module.config.hidden_act in {"silu", "swish"}:
            module.liger_swiglu = swiglu
    return fused_conv
