"""Optional Liger RMSNorm/SwiGLU, Triton kernels, and the routed-expert kernel.

None of them changes checkpoint parameters.
"""

import logging

LIGER_REQUIREMENT = "liger-kernel>=0.8.3,<0.9"

import torch

from .attention.gqa import GQAAttention
from .conv.grouped_causal import GroupedCausalConv
from .mlp.dense import DenseFFN
from .mlp.moe import MoEFFN, SharedExpert
from .norm.rms import RMSNorm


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


def adopt_recorded_qknorm_rope(model, enabled: bool) -> bool:
    """A supported automatic choice may need to keep the checkpoint's eager path."""
    if not enabled:
        for module in model.modules():
            if isinstance(module, GQAAttention):
                module.use_fused_qknorm_rope = False
        logging.getLogger(__name__).info("Resuming with eager QK-Norm+RoPE")
    return fused_qknorm_rope_enabled(model)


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
            kernel and fails where it cannot run; None enables it automatically
            on CUDA/ROCm FP16/BF16 head-scoped pre-RoPE RMSNorm attentions;
            False keeps the eager path.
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

    if use_fused_rmsnorm:
        from .kernels_triton import _MAX_NORM_HIDDEN, triton

        weights = [
            m.weight
            for m in model.modules()
            if isinstance(m, RMSNorm) and m.weight is not None
        ]
        if not weights or any(
            not w.is_cuda
            or w.dtype not in (torch.float16, torch.bfloat16)
            or w.numel() > _MAX_NORM_HIDDEN
            for w in weights
        ):
            raise ValueError(
                "use_fused_rmsnorm requires weighted CUDA/ROCm FP16/BF16 RMSNorm "
                f"with width <= {_MAX_NORM_HIDDEN}"
            )
        if triton is None:
            raise ValueError("use_fused_rmsnorm requires Triton")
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
        elif _uses_swiglu(module) and module.config.hidden_act in {"silu", "swish"}:
            module.liger_swiglu = swiglu
    return fused_conv
