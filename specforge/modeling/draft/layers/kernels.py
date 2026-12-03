"""Optional Liger RMSNorm/SwiGLU and Triton kernels.

None of them changes checkpoint parameters.
"""

import logging

LIGER_REQUIREMENT = "liger-kernel>=0.8.3,<0.9"

import torch

from .attention.gqa import GQAAttention
from .conv.grouped_causal import GroupedCausalConv
from .mlp.dense import DenseFFN
from .norm.rms import RMSNorm


def liger_hidden_act(model):
    """Activation Liger's SwiGLU has to implement for this draft's dense FFNs."""
    activations = sorted(
        {m.config.hidden_act for m in model.modules() if isinstance(m, DenseFFN)}
    )
    unsupported = [name for name in activations if name not in ("silu", "swish")]
    return unsupported[0] if unsupported else (activations or ["none"])[0]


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


def fused_qknorm_rope_unsupported(attentions):
    """Why Triton fused QK-Norm+RoPE cannot run on these attention modules, or None."""
    for module in attentions:
        for norm in (module.q_norm, module.k_norm):
            weight = norm.weight
            if (
                weight is None
                or not weight.is_cuda
                or weight.dtype not in (torch.float16, torch.bfloat16)
            ):
                return "requires CUDA/ROCm FP16/BF16 weights"
    from .kernels_triton import supports_fused_qknorm_rope_dim, triton

    if triton is None:
        return "requires Triton"
    if not all(supports_fused_qknorm_rope_dim(m.config.head_dim) for m in attentions):
        return "requires a power-of-two head_dim in [16, 256]"
    return None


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
):
    """Select the optional kernels of a built draft.

    Args:
        use_liger: Resolved Liger choice; True fails where Liger cannot run.
        use_fused_conv: True requires the Triton grouped convolution and fails
            where it cannot run; None uses it when the draft has grouped
            convolutions that all support it; False keeps the eager one.
        use_fused_qknorm_rope: True requires the Triton fused QK-Norm+RoPE
            kernel and fails where it cannot run; None enables it automatically
            on CUDA/ROCm FP16/BF16 head-scoped pre-RoPE RMSNorm attentions;
            False keeps the eager path.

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

    attentions = [
        m
        for m in model.modules()
        if isinstance(m, GQAAttention) and m.supports_fused_qknorm_rope_config()
    ]
    if use_fused_qknorm_rope is True and not attentions:
        raise ValueError(
            "use_fused_qknorm_rope requires head-scoped pre-RoPE RMSNorm attention"
        )
    qk_reason = (
        fused_qknorm_rope_unsupported(attentions)
        if attentions and use_fused_qknorm_rope is not False
        else None
    )
    if use_fused_qknorm_rope is True and qk_reason:
        raise ValueError(f"use_fused_qknorm_rope {qk_reason}")
    fused_qk = (
        bool(attentions) and use_fused_qknorm_rope is not False and qk_reason is None
    )
    for module in model.modules():
        if isinstance(module, GQAAttention):
            module.use_fused_qknorm_rope = fused_qk and (module in attentions)
    if attentions:
        logging.getLogger(__name__).info(
            "QK-Norm+RoPE uses %s%s",
            "Triton" if fused_qk else "eager",
            (
                f" (auto: {qk_reason})"
                if qk_reason and use_fused_qknorm_rope is None
                else ""
            ),
        )

    if not use_liger:
        for module in model.modules():
            if isinstance(module, RMSNorm):
                module.liger_norm = None
                module.use_fused_triton = False
            elif isinstance(module, DenseFFN):
                module.liger_swiglu = None
        return fused_conv
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise ValueError("Liger kernels require a CUDA/ROCm model")
    rms_norm, swiglu = load_liger_kernels()
    from .kernels_triton import _MAX_NORM_HIDDEN, _next_power_of_2, triton

    for module in model.modules():
        if isinstance(module, RMSNorm):
            # the Liger kernel scales by a weight; weightless norms stay on PyTorch
            module.liger_norm = rms_norm if module.weight is not None else None
            module.use_fused_triton = (
                triton is not None
                and module.weight is not None
                and _next_power_of_2(module.weight.numel()) <= _MAX_NORM_HIDDEN
            )
        elif isinstance(module, DenseFFN) and module.config.hidden_act in {
            "silu",
            "swish",
        }:
            module.liger_swiglu = swiglu
    return fused_conv
