"""MoE load balancing: DeepSeek-V3 aux-loss-free expert-bias updates and auxiliary loss."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from specforge.modeling.draft.layers.inputs import ExpertRouting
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


def validate_balancing_draft(
    draft, settings: dict, *, balance_term: bool = False
) -> None:
    """Validate MoE balancing settings against a resolved DraftConfig before model build."""
    rate = settings.get("bias_update_rate", 0.0)
    if not rate and not balance_term:
        return
    from specforge.config.draft.mlp import MoEFFNSpec

    moe_mlps = [
        draft.mlp_configs[draft.layer_configs[layer_type].mlp]
        for layer_type in draft.layer_types
        if isinstance(
            draft.mlp_configs[draft.layer_configs[layer_type].mlp], MoEFFNSpec
        )
    ]
    if not moe_mlps:
        raise ValueError("MoE load balancing needs a draft with MoE layers")
    if rate and any(not mlp.router.expert_bias for mlp in moe_mlps):
        raise ValueError("bias_update_rate needs router nodes with expert_bias: true")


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


def moe_balance_loss(
    routings: Sequence[ExpertRouting],
    keep: Tensor,
    load: Sequence[Tensor],
    *,
    kept_total: Tensor | None = None,
) -> Tensor:
    """DeepSeek-V3 balance loss: E * sum_e share_e * P_e per layer, averaged (1 when balanced).

    Under sequence parallelism, callers supply global ``load`` counts and
    ``kept_total`` summed over the sequence group; each rank then returns its
    additive share of the full-sequence loss.
    """
    if not routings:
        raise ValueError("moe_balance_loss requires at least one MoE layer routing")
    kept = keep.bool().to(routings[0].scores.device)
    denominator = (
        kept.sum() if kept_total is None else kept_total.to(routings[0].scores.device)
    ).clamp(min=1)
    values = []
    for routing, counts in zip(routings, load, strict=True):
        if kept.shape != (routing.scores.shape[0],):
            raise ValueError(
                f"keep mask shape {tuple(kept.shape)} must match "
                f"token count ({routing.scores.shape[0]},)"
            )
        # L1 normalization is needed for sigmoid scores; no-op for softmax
        probs = (F.normalize(routing.scores, p=1, dim=-1) * kept[:, None]).sum(dim=0)
        probs = probs / denominator
        share = counts.float() / counts.sum().clamp(min=1)
        values.append(probs.numel() * (share * probs).sum())
    return torch.stack(values).mean()


class MoEBalancer:
    """Tracks per-expert token counts, computes balance loss, and updates router expert_bias."""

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
    def from_settings(
        cls, model: nn.Module, settings: dict, *, balance_term: bool = False
    ) -> "MoEBalancer | None":
        if not settings.get("bias_update_rate") and not balance_term:
            return None
        return cls(model, rate=settings["bias_update_rate"])

    @property
    def settings(self) -> dict:
        return {"bias_update_rate": self.rate} if self.rate else {}

    def _routings(self, output):
        routings = output.expert_routing or ()
        if len(routings) != len(self.layers):
            raise ValueError(
                f"expected routing from {len(self.layers)} MoE layers, got {len(routings)}"
            )
        return routings

    def _observe_routings(
        self, routings: Sequence[ExpertRouting], *, keep: Tensor
    ) -> Tensor:
        kept = keep.to(routings[0].expert_ids.device)
        return torch.cat(
            [
                count_tokens_per_expert(
                    routing.expert_ids, kept, layer.config.num_experts
                )
                for layer, routing in zip(self.layers, routings)
            ]
        )

    def observe(self, output, *, keep: Tensor) -> Tensor:
        """Concatenated int64 per-expert token counts for all MoE layers in order."""
        return self._observe_routings(self._routings(output), keep=keep)

    def balance(
        self, output, *, keep: Tensor, sequence_parallel=None
    ) -> tuple[Tensor, Tensor]:
        """Compute this forward's balance loss against its own counts and return both.

        When ``sequence_parallel`` spans multiple ranks, ``counts`` remains this
        rank's local expert counts (for window-wide reduction) while the balance
        loss uses sequence-wide counts and kept token totals so summing across
        the sequence group matches the full-sequence loss and gradients.
        """
        routings = self._routings(output)
        counts = self._observe_routings(routings, keep=keep)
        if sequence_parallel is not None and sequence_parallel.size > 1:
            kept_local = keep.bool().to(counts.device).sum().to(counts.dtype)
            pooled = sequence_parallel.all_reduce_sum(
                torch.cat((counts, kept_local.unsqueeze(0)))
            )
            global_counts = pooled[:-1]
            global_kept = pooled[-1]
            return (
                moe_balance_loss(
                    routings,
                    keep,
                    global_counts.split(self.sizes),
                    kept_total=global_kept,
                ),
                counts,
            )
        return moe_balance_loss(routings, keep, counts.split(self.sizes)), counts

    def apply(self, values) -> dict[str, Tensor]:
        """Update each MoE layer's expert_bias from pooled step counts."""
        loads = [load.float() for load in values[self.statistic].split(self.sizes)]
        if self.rate:
            for layer, load in zip(self.layers, loads):
                layer.gate.update_expert_bias(load, rate=self.rate)
        balance = torch.stack([dispatch_balance(load) for load in loads]).mean()
        return {"moe/step_balance": balance}
