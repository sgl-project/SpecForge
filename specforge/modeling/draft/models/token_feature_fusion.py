"""Token/feature conditioning modules shared by MTP and block-parallel drafts."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import initialization as init

from specforge.config.draft._validation import boolean, positive_int, positive_number
from specforge.config.draft.architecture.mtp_conditioning import (
    LOWRANK_MTP_CONDITIONING_MODES,
    MTPConditioningSpec,
)
from specforge.config.draft.model import DraftConfig
from specforge.config.draft.norm import NormSpec, RMSNormSpec

from ..layers import build_component


class _ZeroLinear(nn.Linear):
    """Leaf Linear initialized to zero so residual adapters start at identity.

    Keeping reset_draft_parameters on the leaf module ensures post-order
    ``apply(_initialize_weights)`` (including FSDP2 meta materialization) and
    HF ``from_pretrained`` partial loads both behave identically.
    """

    def _reset(self) -> None:
        init.zeros_(self.weight)
        if self.bias is not None:
            init.zeros_(self.bias)

    def reset_draft_parameters(self, *, initializer_range: float) -> None:
        self._reset()


class NormalizedTokenFeatureFusion(nn.Module):
    """Fuse aligned [batch, positions, width] tensors without shifting or detaching."""

    def __init__(
        self,
        *,
        hidden_size: int,
        feature_size: int,
        norm: NormSpec,
        residual: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        positive_int("hidden_size", hidden_size)
        positive_int("feature_size", feature_size)
        if type(residual) is not bool:
            raise TypeError("residual must be boolean")
        self.hidden_size, self.feature_size = hidden_size, feature_size
        self.residual = residual
        self.pre_fc_norm_embedding = build_component(
            "norm", norm, hidden_size=hidden_size, device=device, dtype=dtype
        )
        self.pre_fc_norm_hidden = build_component(
            "norm", norm, hidden_size=feature_size, device=device, dtype=dtype
        )
        linear_cls = _ZeroLinear if residual else nn.Linear
        self.fc = linear_cls(
            hidden_size + feature_size,
            hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        if residual:
            self.fc._reset()

    def forward(self, embeddings: Tensor, features: Tensor) -> Tensor:
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.hidden_size:
            raise ValueError("embeddings must be [batch, positions, hidden_size]")
        if (
            features.ndim != 3
            or features.shape[-1] != self.feature_size
            or features.shape[:2] != embeddings.shape[:2]
        ):
            raise ValueError(
                "features must have the configured width and align with embeddings"
            )
        projected = self.fc(
            torch.cat(
                (
                    self.pre_fc_norm_embedding(embeddings),
                    self.pre_fc_norm_hidden(features),
                ),
                dim=-1,
            )
        )
        return embeddings + projected if self.residual else projected


class LowRankMTPResidualConditioner(nn.Module):
    """Low-rank residual adapter adding ``up([silu(]down(rms_norm(h_MTP))[)])`` to ``e_T1``."""

    def __init__(
        self,
        *,
        hidden_size: int,
        feature_size: int,
        rank: int,
        eps: float = 1e-6,
        use_activation: bool = True,
        norm_weight: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        positive_int("hidden_size", hidden_size)
        positive_int("feature_size", feature_size)
        positive_int("rank", rank)
        positive_number("eps", eps)
        boolean("use_activation", use_activation)
        boolean("norm_weight", norm_weight)
        self.hidden_size = hidden_size
        self.feature_size = feature_size
        self.rank = rank
        self.eps = float(eps)
        self.use_activation = use_activation
        self.norm_weight = norm_weight
        self.norm = build_component(
            "norm",
            RMSNormSpec(has_weight=norm_weight, eps=self.eps, weight_offset=0),
            hidden_size=feature_size,
            device=device,
            dtype=dtype,
        )
        self.down = nn.Linear(
            feature_size, rank, bias=False, device=device, dtype=dtype
        )
        self.up = _ZeroLinear(rank, hidden_size, bias=False, device=device, dtype=dtype)
        self.up._reset()

    def forward(self, embeddings: Tensor, features: Tensor) -> Tensor:
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.hidden_size:
            raise ValueError("embeddings must be [batch, positions, hidden_size]")
        if (
            features.ndim != 3
            or features.shape[-1] != self.feature_size
            or features.shape[:2] != embeddings.shape[:2]
        ):
            raise ValueError(
                "features must have the configured width and align with embeddings"
            )
        hidden = self.down(self.norm(features))
        if self.use_activation:
            hidden = F.silu(hidden)
        return embeddings + self.up(hidden)


def build_mtp_conditioner(
    draft: DraftConfig,
    mtp: MTPConditioningSpec | None,
    *,
    device=None,
    dtype=None,
) -> nn.Module | None:
    """Construct the optional T1 MTP conditioning module (None when mtp is disabled)."""
    if mtp is None:
        return None
    if mtp.conditioning in LOWRANK_MTP_CONDITIONING_MODES:
        return LowRankMTPResidualConditioner(
            hidden_size=draft.hidden_size,
            feature_size=mtp.hidden_size,
            rank=mtp.residual_rank,
            eps=mtp.residual_eps,
            use_activation=mtp.conditioning == "residual_lowrank",
            norm_weight=mtp.conditioning == "residual_lowrank_linear_rmsnorm",
            device=device,
            dtype=dtype,
        )
    return NormalizedTokenFeatureFusion(
        hidden_size=draft.hidden_size,
        feature_size=mtp.hidden_size,
        norm=draft.norm_config,
        residual=mtp.conditioning == "residual_fusion",
        device=device,
        dtype=dtype,
    )


def apply_mtp_conditioning(
    embeddings: Tensor,
    mtp_fusion: nn.Module | None,
    mtp_features: Tensor | None,
    *,
    slots: int,
    t1_slot: int | None,
) -> Tensor:
    """Inject aligned external MTP features into each block's T1 slot.

    Non-MTP fast path returns ``embeddings`` untouched without requiring
    whole-block lengths. When enabled, strictly validates both presence and
    exact [batch, num_blocks, feature_size] alignment.
    """
    if mtp_fusion is None and mtp_features is None:
        return embeddings
    if mtp_fusion is None:
        raise ValueError("mtp_features provided for a model without mtp conditioning")
    if mtp_features is None:
        raise ValueError("mtp_features is required when mtp conditioning is configured")
    if embeddings.ndim != 3 or embeddings.shape[1] % slots:
        raise ValueError("embeddings must be [batch, whole draft blocks, hidden_size]")
    if type(t1_slot) is not int or not (0 <= t1_slot < slots):
        raise ValueError(f"t1_slot must be an integer in [0, {slots}), got {t1_slot!r}")
    batch_size, seq_len, hidden_size = embeddings.shape
    num_blocks = seq_len // slots
    blocks = embeddings.reshape(batch_size, num_blocks, slots, hidden_size)
    conditioned = mtp_fusion(blocks[..., t1_slot, :], mtp_features)
    return torch.cat(
        (
            blocks[..., :t1_slot, :],
            conditioned.unsqueeze(-2),
            blocks[..., t1_slot + 1 :, :],
        ),
        dim=-2,
    ).flatten(1, 2)
