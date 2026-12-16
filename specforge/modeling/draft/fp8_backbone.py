"""Opt-in delayed-scale FP8 projections for a built draft's backbone.

It sits above ``layers`` because it also configures model-owned feature fusion.
"""

import logging

import torch

from specforge.config.draft.attention import AttentionSpec
from specforge.config.draft.mlp import FFNSpec

from .layers.attention.gqa import GQAAttention
from .layers.mlp.dense import DenseFFN
from .models.eagle_fusion import AuxiliaryFeatureProjection, EagleDecoderStage
from .models.target_features import TargetFeatureFusion
from .models.token_feature_fusion import (
    LowRankMTPResidualConditioner,
    NormalizedTokenFeatureFusion,
)

# Feature fusion without an FP8 path. EAGLE's cached rollout also runs its first
# stage's query, key and value projections outside GQAAttention.forward.
_UNCOVERED_FUSIONS = (
    AuxiliaryFeatureProjection,
    EagleDecoderStage,
    LowRankMTPResidualConditioner,
    NormalizedTokenFeatureFusion,
)


def _uncovered(module) -> bool:
    # Attention and FFN modules keep the registered spec they were built from,
    # so a newly registered type is refused until it has an FP8 path.
    spec = getattr(module, "config", None)
    return (
        isinstance(module, _UNCOVERED_FUSIONS)
        or (isinstance(spec, AttentionSpec) and not isinstance(module, GQAAttention))
        or (isinstance(spec, FFNSpec) and not isinstance(module, DenseFFN))
    )


def configure_fp8_backbone(model) -> None:
    """Run every attention, FFN and feature-fusion projection of ``model`` in FP8.

    Fails, rather than leave part of the backbone in BF16, when the draft has
    attention, FFN or feature fusion without an FP8 path, and when the
    weights, GPU or Triton cannot run the kernels.
    """
    uncovered = sorted({type(m).__name__ for m in model.modules() if _uncovered(m)})
    if uncovered:
        raise ValueError(
            f"fp8_backbone has no FP8 path for {', '.join(uncovered)}; it covers "
            "GQA/MHA attention, dense FFN and target-feature fusion only"
        )
    attentions = [m for m in model.modules() if isinstance(m, GQAAttention)]
    ffns = [m for m in model.modules() if isinstance(m, DenseFFN)]
    fusions = [m for m in model.modules() if isinstance(m, TargetFeatureFusion)]
    if not attentions and not ffns and not fusions:
        raise ValueError(
            "fp8_backbone requires at least one GQAAttention, DenseFFN, or "
            "TargetFeatureFusion module"
        )

    linears = []
    for attn in attentions:
        linears.extend((attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj))
    for ffn in ffns:
        linears.extend((ffn.gate_proj, ffn.up_proj, ffn.down_proj))
    for fusion in fusions:
        linears.append(fusion.fc)

    devices = set()
    for linear in linears:
        weight = linear.weight
        if not weight.is_cuda or weight.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("fp8_backbone requires CUDA FP16/BF16 backbone weights")
        out_features, in_features = weight.shape
        if out_features % 16 != 0 or in_features % 16 != 0:
            raise ValueError(
                "fp8_backbone requires linear dimensions divisible by 16, "
                f"got ({out_features}, {in_features})"
            )
        devices.add(weight.device)

    for device in devices:
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) < (8, 9):
            raise ValueError(
                f"fp8_backbone requires Ada/Hopper/Blackwell CUDA sm>=8.9, got sm_{major}{minor}"
            )

    try:
        from .layers.fp8_triton import (
            DelayedFP8Projections,
            DelayedFP8Scales,
            DelayedFP8Weight,
        )
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] != "triton":
            raise
        raise ImportError("fp8_backbone requires Triton") from error

    projections = []

    def project(device, *weights):
        created = DelayedFP8Projections(weights, device)
        projections.append(created)
        return created

    # Module order fixes the order of the pooled maxima and of the saved scales.
    # Each linear has one weight state, shared by every input it projects.
    for module in model.modules():
        if isinstance(module, GQAAttention):
            device = module.q_proj.weight.device
            q, k, v, o = (DelayedFP8Weight(device) for _ in range(4))
            # Hidden states, target context and attention output.
            module._fp8_projections = (
                project(device, q, k, v),
                project(device, k, v),
                project(device, o),
            )
        elif isinstance(module, DenseFFN):
            device = module.gate_proj.weight.device
            gate, up, down = (DelayedFP8Weight(device) for _ in range(3))
            module._fp8_projections = (
                project(device, gate, up),
                project(device, down),
            )
        elif isinstance(module, TargetFeatureFusion):
            device = module.fc.weight.device
            module._fp8_projections = (project(device, DelayedFP8Weight(device)),)
    model.delayed_scales = DelayedFP8Scales(projections)

    logging.getLogger(__name__).info(
        "Delayed-scale FP8 backbone enabled (%d attention, %d FFN, %d fusion modules)",
        len(attentions),
        len(ffns),
        len(fusions),
    )
