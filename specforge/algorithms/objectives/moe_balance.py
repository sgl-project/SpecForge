"""MoE load balancing: DeepSeek-V3's aux-loss-free bias update and its auxiliary loss."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from specforge.modeling.draft.layers.mlp import MoEFFN

from .base import check_options

# The load the auxiliary loss balances: this forward's own, or the window's over every rank.
AUX_LOSS_TYPES = ("microbatch_wise", "batch_wise")
# The options that join a resume contract only while balancing is on.
BALANCING_OPTIONS = ("bias_update_rate", "aux_loss_type")
# The after-step statistic: every MoE layer's tokens per expert, in order, one int64 tensor.
EXPERT_COUNTS = "moe_expert_counts"
# The replay statistic of batch_wise balancing: the same counts, pooled over the window before the gradient pass.
BALANCE_LOAD = "moe_balance_load"


def check_aux_loss_type(value: str) -> None:
    if value not in AUX_LOSS_TYPES:
        raise ValueError(
            f"invalid aux_loss_type: {value!r}; expected one of {AUX_LOSS_TYPES}"
        )


def balancing_settings(options: dict) -> dict:
    """The balancing options with defaults filled in and checked."""
    settings = {"bias_update_rate": 0.0, "aux_loss_type": "microbatch_wise", **options}
    if settings["bias_update_rate"] is None:  # check_options lets None through
        raise ValueError(
            "bias_update_rate takes a number; 0 leaves the expert bias still"
        )
    check_options(nonnegative={"bias_update_rate": settings["bias_update_rate"]})
    check_aux_loss_type(settings["aux_loss_type"])
    return settings


def count_tokens_per_expert(
    expert_ids: Tensor, keep: Tensor, num_experts: int
) -> Tensor:
    """[T, K] expert ids and a [T] keep mask -> int64 [E] counts over the kept tokens."""
    kept = keep.to(expert_ids.dtype)[:, None].expand_as(expert_ids).reshape(-1)
    # scatter_add_, not bincount: bincount reads the index range on the host.
    return expert_ids.new_zeros(num_experts).scatter_add_(
        0, expert_ids.reshape(-1), kept
    )


def dispatch_balance(counts: Tensor) -> Tensor:
    """A dispatch's balance against itself: 1 when uniform, E / K when collapsed."""
    share = counts.float() / counts.sum().clamp(min=1)
    return share.numel() * share.square().sum()


def moe_balance_loss(output, keep: Tensor, load) -> Tensor:
    """E * sum_e share_e * P_e per layer with its own E, averaged; 1 when balanced; gradient through P_e only."""
    kept = keep.to(output.expert_routing[0].expert_ids.device)
    values = []
    for routing, counts in zip(output.expert_routing, load):
        # P_e over the kept tokens; the L1 normalization matters for sigmoid scores only.
        probs = (F.normalize(routing.scores, p=1, dim=-1) * kept[:, None]).sum(dim=0)
        probs = probs / kept.sum().clamp(min=1)
        share = counts.float() / counts.sum().clamp(min=1)
        values.append(probs.numel() * (share * probs).sum())
    return torch.stack(values).mean()


class BalancedObjective:
    """What a protocol whose draft may route adds: pooled after-step statistics go to the model's balancer."""

    def apply_statistics(self, model, values):
        return model.statistics.apply(values)


class MoEBalancer:
    """The objectives' StepStatistics for MoE drafts: a forward's counts and balance loss; the bias step from a window's counts."""

    statistic = EXPERT_COUNTS

    def __init__(
        self,
        model: nn.Module,
        *,
        rate: float,
        aux_loss_type: str = "microbatch_wise",
        balance_term: bool = False,
    ):
        check_aux_loss_type(aux_loss_type)
        self.rate = rate
        self.aux_loss_type = aux_loss_type
        # batch_wise balancing with the term on: the load is pooled over the window in a prepass.
        self.replay_statistic = (
            BALANCE_LOAD if aux_loss_type == "batch_wise" and balance_term else None
        )
        self.layers = [m for m in model.modules() if isinstance(m, MoEFFN)]
        if not self.layers:
            raise ValueError("MoE load balancing needs a draft with MoE layers")
        if rate and any(layer.gate.expert_bias is None for layer in self.layers):
            raise ValueError(
                "bias_update_rate needs router nodes with expert_bias: true"
            )
        # Counts stay per layer: the layers' expert counts may differ.
        self.sizes = [layer.config.num_experts for layer in self.layers]

    @classmethod
    def from_settings(
        cls, model: nn.Module, settings: dict, *, balance_term: bool = False
    ) -> "MoEBalancer | None":
        """A balancer from balancing_settings; None while the bias stays and no balance term is on."""
        if not settings.get("bias_update_rate") and not balance_term:
            return None
        return cls(
            model,
            rate=settings["bias_update_rate"],
            aux_loss_type=settings["aux_loss_type"],
            balance_term=balance_term,
        )

    @property
    def settings(self) -> dict:
        """The StepStatistics contract: the options that built this balancer."""
        return {"bias_update_rate": self.rate, "aux_loss_type": self.aux_loss_type}

    def _routings(self, output):
        routings = output.expert_routing or ()
        if len(routings) != len(self.layers):
            raise ValueError(
                f"expected routing from {len(self.layers)} MoE layers, got {len(routings)}"
            )
        return routings

    def observe(self, output, *, keep: Tensor) -> Tensor:
        """This forward's kept tokens per expert, every layer in order, as one int64 tensor."""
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

    def balance(self, output, *, keep: Tensor, load=None) -> tuple[Tensor, Tensor]:
        """This forward's balance loss against `load` (the pooled window's counts) or its own counts, and its counts."""
        counts = self.observe(output, keep=keep)
        source = counts if load is None else load.to(counts.device)
        return moe_balance_loss(output, keep, source.split(self.sizes)), counts

    def apply(self, values) -> dict[str, Tensor]:
        """After an optimizer step: the window's pooled counts move each layer's bias; the step's balance."""
        loads = [load.float() for load in values[self.statistic].split(self.sizes)]
        if self.rate:
            for layer, load in zip(self.layers, loads):
                layer.gate.update_expert_bias(load, rate=self.rate)
        balance = torch.stack([dispatch_balance(load) for load in loads]).mean()
        return {"moe/step_balance": balance}
