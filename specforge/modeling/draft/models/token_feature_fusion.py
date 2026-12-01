"""Token/feature conditioning modules shared by MTP and DMTP draft inputs."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import initialization as init

from specforge.config.draft._validation import positive_int, positive_number
from specforge.config.draft.norm import NormSpec

from ..layers import build_component


class _ZeroInitLinear(nn.Linear):
    """Linear projection initialized to zero so residual adapters start at identity."""

    def reset_draft_parameters(self) -> None:
        init.zeros_(self.weight)
        if self.bias is not None:
            init.zeros_(self.bias)


class NormalizedTokenFeatureFusion(nn.Module):
    """Fuse aligned [batch, positions, width] tensors without shifting or detaching.

    When ``residual=False`` (default), returns ``fc(cat(norm(e), norm(f)))``.
    When ``residual=True``, zero-initializes ``fc`` and returns ``e + fc(...)``.
    """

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
        linear_cls = _ZeroInitLinear if residual else nn.Linear
        self.fc = linear_cls(
            hidden_size + feature_size,
            hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        if residual:
            self.fc.reset_draft_parameters()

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
    """Low-rank residual adapter adding ``up(silu(down(rms_norm(h_MTP))))`` to ``e_T1``.

    Matches the released DMTP 27B conditioner (``MTPT1Residual``): parameter-free
    fp32 RMS normalization on ``features``, SiLU bottleneck of width ``rank``, and
    zero-initialized ``up`` projection so training starts at identity on ``e_T1``.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        feature_size: int,
        rank: int,
        eps: float = 1e-6,
        device=None,
        dtype=None,
    ):
        super().__init__()
        positive_int("hidden_size", hidden_size)
        positive_int("feature_size", feature_size)
        positive_int("rank", rank)
        positive_number("eps", eps)
        self.hidden_size = hidden_size
        self.feature_size = feature_size
        self.rank = rank
        self.eps = float(eps)
        self.down = nn.Linear(
            feature_size, rank, bias=False, device=device, dtype=dtype
        )
        self.up = _ZeroInitLinear(
            rank, hidden_size, bias=False, device=device, dtype=dtype
        )
        self.up.reset_draft_parameters()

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
        h = features.float()
        normalized = (
            h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + self.eps)
        ).to(features.dtype)
        residual = self.up(F.silu(self.down(normalized)))
        return embeddings + residual
