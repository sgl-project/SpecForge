"""MoE load balancing via DeepSeek-V3 aux-loss-free expert-bias updates."""

import torch
from torch import Tensor, nn

from specforge.modeling.draft.layers.mlp import MoEFFN

from .base import check_options

BALANCING_OPTIONS = ("bias_update_rate",)
EXPERT_COUNTS = "moe_expert_counts"


def balancing_settings(options: dict) -> dict:
    """Validate balancing options and fill defaults."""
    settings = {"bias_update_rate": 0.0, **options}
    if settings["bias_update_rate"] is None:  # check_options allows None
        raise ValueError(
            "bias_update_rate takes a number; 0 leaves the expert bias still"
        )
    check_options(nonnegative={"bias_update_rate": settings["bias_update_rate"]})
    return settings


def count_tokens_per_expert(
    expert_ids: Tensor, keep: Tensor, num_experts: int
) -> Tensor:
    """Count kept tokens per expert from `[T, K]` expert ids and `[T]` keep mask."""
    if keep.shape != (expert_ids.shape[0],):
        raise ValueError(
            f"keep mask shape {tuple(keep.shape)} must match "
            f"token count ({expert_ids.shape[0]},)"
        )
    kept = keep.bool().to(expert_ids.dtype)[:, None].expand_as(expert_ids).reshape(-1)
    # scatter_add_, not bincount: bincount syncs index bounds on host
    return expert_ids.new_zeros(num_experts).scatter_add_(
        0, expert_ids.reshape(-1), kept
    )


def dispatch_balance(counts: Tensor) -> Tensor:
    """Load balance ratio: 1 when uniform, E / K when collapsed."""
    share = counts.float() / counts.sum().clamp(min=1)
    return share.numel() * share.square().sum()


class MoEBalancer:
    """Tracks per-expert token counts across a step and updates router expert_bias."""

    statistic = EXPERT_COUNTS

    def __init__(self, model: nn.Module, *, rate: float):
        self.rate = rate
        self.layers = [m for m in model.modules() if isinstance(m, MoEFFN)]
        if not self.layers:
            raise ValueError("MoE load balancing needs a draft with MoE layers")
        if rate and any(layer.gate.expert_bias is None for layer in self.layers):
            raise ValueError(
                "bias_update_rate needs router nodes with expert_bias: true"
            )
        if rate and any(not layer.gate.weight.requires_grad for layer in self.layers):
            raise ValueError("bias_update_rate cannot update frozen MoE routers")
        self.sizes = [layer.config.num_experts for layer in self.layers]

    @classmethod
    def from_settings(cls, model: nn.Module, settings: dict) -> "MoEBalancer | None":
        if not settings.get("bias_update_rate"):
            return None
        return cls(model, rate=settings["bias_update_rate"])

    @property
    def settings(self) -> dict:
        return {"bias_update_rate": self.rate}

    def _routings(self, output):
        routings = output.expert_routing or ()
        if len(routings) != len(self.layers):
            raise ValueError(
                f"expected routing from {len(self.layers)} MoE layers, got {len(routings)}"
            )
        return routings

    def observe(self, output, *, keep: Tensor) -> Tensor:
        """Concatenated int64 per-expert token counts for all MoE layers in order."""
        routings = self._routings(output)
        kept = keep.to(routings[0].expert_ids.device)
        return torch.cat(
            [
                count_tokens_per_expert(
                    routing.expert_ids, kept, layer.config.num_experts
                )
                for layer, routing in zip(self.layers, routings)
            ]
        )

    def apply(self, values) -> dict[str, Tensor]:
        """Update each MoE layer's expert_bias from pooled step counts."""
        loads = [load.float() for load in values[self.statistic].split(self.sizes)]
        if self.rate:
            for layer, load in zip(self.layers, loads):
                layer.gate.update_expert_bias(load, rate=self.rate)
        balance = torch.stack([dispatch_balance(load) for load in loads]).mean()
        return {"moe/step_balance": balance}
